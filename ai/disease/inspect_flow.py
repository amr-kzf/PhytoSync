"""Local, API-free diagnostic subtool to trace and visualize every phase of leaf disease detection.

Generates:
  1. <stem>_flow_dashboard.png   — Input, HSV foliage mask, Top-1 & Top-2 Grad-CAM, Top-10 classes, Crop mass
  2. <stem>_signal_and_logits.png — RGB/HSV histograms, Raw logits vs Softmax, 5-view TTA probability heatmap
  3. <stem>_cnn_layers.png        — All CNN feature blocks (0..N), layer stats, Top-8 final-block channels
  4. <stem>_internals.png         — 5 TTA de-normalized views + Raw Top-1/Top-2 Grad-CAM maps
  5. <stem>_leaf_crops.png        — Annotated multi-leaf image + cropped leaf snippets with confidence scores
  6. <stem>_flow.log              — Full human-readable phase-by-phase execution log
  7. <stem>_flow_log.json         — Structured JSON trace of all metrics and outputs

Usage:
    python -m ai.disease.inspect_flow --image path/to/leaf.jpg
    python -m ai.disease.inspect_flow --image path/to/plant.jpg --crop tomato --output-dir artifacts/flow_debug --show
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageStat

from ai.advisory.advisory import precautions_for
from ai.advisory.image_quality import analyze_image_quality
from ai.disease.pipeline import run_multi_leaf_pipeline
from ai.service import get_active_predictor


TTA_VIEW_NAMES = [
    "View 1: Resize(224)",
    "View 2: Resize(224) + HFlip",
    "View 3: Resize(256) + Crop(224)",
    "View 4: Resize(256) + Crop(224) + HFlip",
    "View 5: Resize(240) + Crop(224)",
]


def _shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


def _denormalize_tensor(tensor, architecture: str) -> np.ndarray:
    """Convert a normalized CHW tensor back to HWC uint8 RGB for visualization."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    if architecture == "mobilenet_v2":
        arr = np.clip(arr, 0.0, 1.0)
    else:
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        arr = np.clip(arr * std + mean, 0.0, 1.0)
    return (arr * 255).astype(np.uint8)


def _compute_foliage_mask(rgb_image: Image.Image) -> tuple[np.ndarray, float, list[float], np.ndarray]:
    """Reproduce the HSV chlorophyll/necrosis mask used by analyze_image_quality."""
    stat = ImageStat.Stat(rgb_image)
    hsv_arr = np.array(rgb_image.convert("HSV"))
    h, s, v = hsv_arr.transpose(2, 0, 1)
    mask = (h >= 18) & (h <= 115) & (s >= 20) & (v >= 20)
    return mask, float(np.mean(mask)), list(stat.var), hsv_arr


def _compute_gradcam_map(model, input_tensor, target_class_idx: int) -> np.ndarray | None:
    """Compute raw normalized 2D Grad-CAM map (0..1) for the target class."""
    import torch

    if hasattr(model, "features") and len(model.features) >= 9:
        target_layer = model.features[8]
    elif hasattr(model, "features"):
        target_layer = model.features[-1]
    else:
        return None

    activations = []
    gradients = []

    h_fwd = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
    h_bwd = target_layer.register_full_backward_hook(lambda _m, _gi, gout: gradients.append(gout[0]))
    try:
        t = input_tensor.clone().detach().requires_grad_(True)
        model.eval()
        model.zero_grad()
        out = model(t)
        score = out[0, target_class_idx] if out.ndim == 2 else out[target_class_idx]
        score.backward()
        if not activations or not gradients:
            return None
        act = activations[0].detach()
        grad = gradients[0].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=1, keepdim=True)).squeeze().cpu().numpy()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            return (cam - cam_min) / (cam_max - cam_min)
        return np.zeros_like(cam)
    finally:
        h_fwd.remove()
        h_bwd.remove()


def _capture_all_feature_blocks(model, base_tensor) -> tuple[list[dict], list[tuple[int, float, np.ndarray]]]:
    """Capture spatial activation maps and stats for every block in model.features, plus top-8 final channels."""
    import torch

    if not hasattr(model, "features"):
        return [], []

    blocks_info: list[dict] = []
    final_tensor_holder: list[torch.Tensor] = []
    hooks = []
    n_blocks = len(model.features)

    for idx in range(n_blocks):
        def _make_hook(block_idx: int):
            def _hook(_m, _i, out):
                act = out[0].detach().cpu()  # (C, H, W)
                arr = act.numpy()
                spatial = np.abs(arr).mean(axis=0)
                s_min, s_max = float(spatial.min()), float(spatial.max())
                norm_spatial = (spatial - s_min) / (s_max - s_min) if (s_max - s_min) > 1e-8 else np.zeros_like(spatial)
                sparsity = float(np.mean(np.abs(arr) < 1e-3))
                blocks_info.append({
                    "block": f"features[{block_idx}]",
                    "shape": list(arr.shape),
                    "mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std()), 4),
                    "max": round(float(arr.max()), 4),
                    "sparsity": round(sparsity, 4),
                    "spatial_map": norm_spatial,
                })
                if block_idx == n_blocks - 1:
                    final_tensor_holder.append(act)
            return _hook
        hooks.append(model.features[idx].register_forward_hook(_make_hook(idx)))

    try:
        with torch.inference_mode():
            model(base_tensor)
    finally:
        for h in hooks:
            h.remove()

    top_channels: list[tuple[int, float, np.ndarray]] = []
    if final_tensor_holder:
        final_arr = final_tensor_holder[0].numpy()  # (C, H, W)
        ch_means = final_arr.mean(axis=(1, 2))
        top_ch_idx = np.argsort(ch_means)[::-1][:8]
        for ch_i in top_ch_idx:
            ch_map = final_arr[ch_i]
            c_min, c_max = float(ch_map.min()), float(ch_map.max())
            norm_ch = (ch_map - c_min) / (c_max - c_min) if (c_max - c_min) > 1e-8 else np.zeros_like(ch_map)
            top_channels.append((int(ch_i), float(ch_means[ch_i]), norm_ch))

    return blocks_info, top_channels


def _overlay_cam(orig_arr: np.ndarray, cam_map: np.ndarray, orig_size: tuple[int, int]) -> np.ndarray:
    cam_resized = np.array(
        Image.fromarray((cam_map * 255).astype(np.uint8)).resize(orig_size, Image.BILINEAR)
    ) / 255.0
    heatmap = (matplotlib.colormaps["jet"](cam_resized)[:, :, :3] * 255).astype(np.uint8)
    return (0.55 * orig_arr + 0.45 * heatmap).astype(np.uint8)


def inspect_image_flow(
    image_path: str | Path,
    output_dir: str | Path = "artifacts/flow_debug",
    crop_filter: str | None = None,
    show: bool = False,
) -> dict:
    """Run local disease detection on an image, log all phases, and save diagnostic plots."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    log_lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        log_lines.append(msg)

    log("=" * 78)
    log(f"[PhytoSync Local Flow Inspector] Image: {img_path}")
    log("=" * 78)

    # ── PHASE 1: Load & Inspect Input Image ──────────────────────────────────
    t0 = time.perf_counter()
    raw_bytes = img_path.read_bytes()
    orig_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    orig_arr = np.array(orig_image)
    foliage_mask, foliage_ratio, channel_vars, hsv_arr = _compute_foliage_mask(orig_image)

    rgb_means = orig_arr.mean(axis=(0, 1))
    rgb_stds = orig_arr.std(axis=(0, 1))
    hsv_means = hsv_arr.mean(axis=(0, 1))

    log("\n[Phase 1: Input & Color Signal Statistics]")
    log(f"  - Size        : {orig_image.size[0]}x{orig_image.size[1]} px (RGB), {len(raw_bytes) / 1024:.1f} KB")
    log(f"  - RGB Mean    : R={rgb_means[0]:.1f}, G={rgb_means[1]:.1f}, B={rgb_means[2]:.1f}")
    log(f"  - RGB Std     : R={rgb_stds[0]:.1f}, G={rgb_stds[1]:.1f}, B={rgb_stds[2]:.1f}")
    log(f"  - Channel Var : R={channel_vars[0]:.1f}, G={channel_vars[1]:.1f}, B={channel_vars[2]:.1f} (min threshold >= 12.0)")
    log(f"  - HSV Mean    : H={hsv_means[0]:.1f}, S={hsv_means[1]:.1f}, V={hsv_means[2]:.1f}")
    log(f"  - Foliage Mask: {foliage_ratio:.2%} plant-like HSV pixels (Hue 18..115, S>=20, V>=20)")

    # ── PHASE 2: Load Local PyTorch Model ────────────────────────────────────
    predictor, model_mode, model_notice = get_active_predictor(raise_if_unconfigured=True)
    assert predictor is not None
    predictor._load()
    classes: list[str] = predictor._classes  # type: ignore[assignment]
    model = predictor._model
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weight_mb = Path(predictor.weights_path).stat().st_size / (1024 * 1024)

    log("\n[Phase 2: Model Artifact & Architecture]")
    log(f"  - Mode        : {model_mode}")
    log(f"  - Architecture: {predictor.architecture}")
    log(f"  - Weights     : {predictor.weights_path} ({weight_mb:.2f} MB)")
    log(f"  - Parameters  : {total_params:,} total ({trainable_params:,} trainable)")
    log(f"  - Classes     : {len(classes)}")

    # ── PHASE 3: TTA Multi-View Preprocessing & Forward Pass ─────────────────
    tta_tensors = [t(orig_image) for t in predictor._tta_transforms]  # type: ignore[union-attr]
    batch = torch.stack(tta_tensors)
    with torch.inference_mode():
        logits_batch = model(batch)
        probs_batch = torch.softmax(logits_batch, dim=1)
        mean_logits = logits_batch.mean(dim=0)
        mean_probs = probs_batch.mean(dim=0)

    log("\n[Phase 3: Test-Time Augmentation (5 Views) & Tensor Stats]")
    tta_view_summaries = []
    for i, (view_name, tensor_v, p_vec) in enumerate(zip(TTA_VIEW_NAMES, tta_tensors, probs_batch)):
        p_np = p_vec.cpu().numpy()
        top2_vals, top2_idx = torch.topk(p_vec, k=2)
        lbl = classes[int(top2_idx[0])]
        conf = float(top2_vals[0])
        margin = float(top2_vals[0] - top2_vals[1])
        ent = _shannon_entropy(p_np)
        t_np = tensor_v.cpu().numpy()
        tta_view_summaries.append({
            "view": view_name,
            "label": lbl,
            "confidence": round(conf, 4),
            "margin_top1_top2": round(margin, 4),
            "entropy_bits": round(ent, 4),
            "tensor_mean": round(float(t_np.mean()), 4),
            "tensor_std": round(float(t_np.std()), 4),
        })
        log(
            f"  - {view_name:<38} -> {lbl} ({conf:.2%}, margin={margin:.2%}, H={ent:.2f} bits, "
            f"tensor mean={t_np.mean():.2f}, std={t_np.std():.2f})"
        )

    # ── PHASE 4: Ensemble Classification, Logits & Crop Aggregation ──────────
    result = predictor.predict_bytes(raw_bytes, use_tta=True, generate_cam=False, crop_filter=crop_filter)
    mean_probs_np = mean_probs.cpu().numpy()
    ensemble_entropy = _shannon_entropy(mean_probs_np)
    max_entropy = math.log2(len(classes))

    top10_vals, top10_idx = torch.topk(mean_probs, k=min(10, len(classes)))
    top10 = []
    cum_prob = 0.0
    log("\n[Phase 4: Ensemble Logits, Probabilities & Crop Aggregation]")
    log(f"  - Primary     : {result.label} ({result.confidence:.2%})")
    log(f"  - Entropy     : {ensemble_entropy:.3f} / {max_entropy:.3f} bits (normalized uncertainty: {ensemble_entropy / max_entropy:.1%})")
    if result.crop_filter_applied:
        log(f"  - Crop Filter : {result.crop_filter_applied}")
    log("  - Top-10 Classes:")
    for rank, (val, idx) in enumerate(zip(top10_vals, top10_idx), start=1):
        p_val = float(val)
        logit_val = float(mean_logits[int(idx)])
        cum_prob += p_val
        cls_lbl = classes[int(idx)]
        top10.append({
            "rank": rank,
            "label": cls_lbl,
            "confidence": round(p_val, 4),
            "mean_logit": round(logit_val, 4),
            "cumulative_prob": round(cum_prob, 4),
        })
        log(f"      #{rank:2d} {cls_lbl:<42} prob={p_val:6.2%}  logit={logit_val:+7.3f}  cum={cum_prob:6.2%}")

    crop_sums: dict[str, float] = {}
    for p_val, cls_name in zip(mean_probs_np, classes):
        crop_key = cls_name.split("___")[0].replace("_", " ")
        crop_sums[crop_key] = crop_sums.get(crop_key, 0.0) + float(p_val)
    all_crops = sorted(crop_sums.items(), key=lambda x: -x[1])
    log("  - Crop-Family Mass (Top 6): " + ", ".join(f"{c} ({v:.1%})" for c, v in all_crops[:6]))

    # ── PHASE 5: All CNN Feature Blocks, Top Channels & Top-1/Top-2 Grad-CAM ─
    base_tensor = predictor._transform(orig_image).unsqueeze(0)  # type: ignore[misc]
    blocks_info, top_channels = _capture_all_feature_blocks(model, base_tensor)

    top1_idx = classes.index(result.label) if result.label in classes else int(top10_idx[0])
    top2_idx = int(top10_idx[1]) if len(top10_idx) > 1 else top1_idx
    top2_label = classes[top2_idx]

    cam_top1 = _compute_gradcam_map(model, base_tensor, top1_idx)
    cam_top2 = _compute_gradcam_map(model, base_tensor, top2_idx) if top2_idx != top1_idx else None

    log("\n[Phase 5: Layer-by-Layer CNN Feature Maps & Grad-CAM]")
    for b in blocks_info:
        c, h, w = b["shape"]
        log(
            f"  - {b['block']:<14} shape=({c:4d}, {h:3d}, {w:3d})  mean={b['mean']:+.4f}  "
            f"std={b['std']:.4f}  max={b['max']:.3f}  sparsity={b['sparsity']:.1%}"
        )
    if top_channels:
        log("  - Top-8 Final-Block Channels: " + ", ".join(f"ch{ch} ({val:+.3f})" for ch, val, _ in top_channels))
    if cam_top1 is not None:
        log(f"  - Grad-CAM Top-1 ({result.label}): shape={cam_top1.shape[0]}x{cam_top1.shape[1]}, mean={cam_top1.mean():.3f}")
    if cam_top2 is not None:
        log(f"  - Grad-CAM Top-2 ({top2_label}): shape={cam_top2.shape[0]}x{cam_top2.shape[1]}, mean={cam_top2.mean():.3f}")

    # ── PHASE 6: Image Quality Gate & Decision Audit ─────────────────────────
    is_valid_plant, warnings = analyze_image_quality(orig_image, result.confidence, result.alternatives)
    precautions = precautions_for(result.label) if is_valid_plant else [
        "Upload a clear, focused, close-up photograph of a crop leaf."
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    log("\n[Phase 6: Quality Gate Audit & Advisory Decision]")
    log(f"  - Gate 1 (Non-Blank Var>=12): {'PASS' if any(v >= 12.0 for v in channel_vars) else 'FAIL'}")
    log(f"  - Gate 2 (Foliage >= 6%)    : {'PASS' if foliage_ratio >= 0.06 else 'FAIL'} ({foliage_ratio:.2%})")
    log(f"  - Gate 3 (Confidence >= 25%): {'PASS' if result.confidence >= 0.25 else 'FAIL'} ({result.confidence:.2%})")
    log(f"  - Final Valid Plant         : {is_valid_plant}")
    for w in warnings:
        log(f"  - Warning                   : {w}")
    log(f"  - Precautions Count         : {len(precautions)}")
    log(f"  - Total Inspection Time     : {elapsed_ms:.1f} ms")

    # ── PLOT 1: Main Detection Flow Dashboard ────────────────────────────────
    fig1 = plt.figure(figsize=(17, 10), dpi=130)
    fig1.suptitle(
        f"PhytoSync Detection Flow — {img_path.name}  |  Top-1: {result.label} ({result.confidence:.1%})  |  Entropy: {ensemble_entropy:.2f} bits",
        fontsize=13,
        fontweight="bold",
    )
    gs1 = fig1.add_gridspec(2, 3, hspace=0.35, wspace=0.28)

    ax1 = fig1.add_subplot(gs1[0, 0])
    ax1.imshow(orig_image)
    ax1.set_title(f"1. Input Image ({orig_image.size[0]}x{orig_image.size[1]})")
    ax1.axis("off")

    ax2 = fig1.add_subplot(gs1[0, 1])
    mask_vis = orig_arr.copy()
    mask_vis[~foliage_mask] = (mask_vis[~foliage_mask] * 0.22).astype(np.uint8)
    ax2.imshow(mask_vis)
    ax2.set_title(f"2. HSV Foliage Mask ({foliage_ratio:.1%} foliage)")
    ax2.axis("off")

    ax3 = fig1.add_subplot(gs1[0, 2])
    if cam_top1 is not None:
        ax3.imshow(_overlay_cam(orig_arr, cam_top1, orig_image.size))
        ax3.set_title(f"3. Grad-CAM Top-1: {result.label.split('___')[-1].replace('_', ' ')}")
    else:
        ax3.text(0.5, 0.5, "Grad-CAM unavailable", ha="center", va="center")
        ax3.set_title("3. Grad-CAM Top-1")
    ax3.axis("off")

    ax4 = fig1.add_subplot(gs1[1, 0:2])
    top10_rev = list(reversed(top10))
    labels10 = [item["label"].replace("___", " — ").replace("_", " ") for item in top10_rev]
    confs10 = [item["confidence"] * 100 for item in top10_rev]
    colors10 = ["#286543" if i == len(top10_rev) - 1 else "#87AA83" for i in range(len(top10_rev))]
    ax4.barh(labels10, confs10, color=colors10)
    ax4.set_xlim(0, 108)
    ax4.set_xlabel("Confidence (%)")
    ax4.set_title("4. Top-10 Disease Probabilities (5-View TTA Ensemble)")
    for idx_b, val_b in enumerate(confs10):
        ax4.text(val_b + 1.0, idx_b, f"{val_b:.1f}%", va="center", fontsize=8)

    ax5 = fig1.add_subplot(gs1[1, 2])
    top_crops = all_crops[:8]
    c_names = [c for c, _ in reversed(top_crops)]
    c_vals = [v * 100 for _, v in reversed(top_crops)]
    ax5.barh(c_names, c_vals, color="#4C8068")
    ax5.set_xlim(0, 108)
    ax5.set_xlabel("Probability Mass (%)")
    ax5.set_title("5. Crop-Family Probability Sum")
    for idx_c, val_c in enumerate(c_vals):
        ax5.text(val_c + 1.0, idx_c, f"{val_c:.1f}%", va="center", fontsize=8)

    dashboard_path = out_dir / f"{stem}_flow_dashboard.png"
    fig1.savefig(dashboard_path, bbox_inches="tight")

    # ── PLOT 2: Color Histograms, Logits & TTA View Heatmap ──────────────────
    fig2 = plt.figure(figsize=(17, 10), dpi=130)
    fig2.suptitle(f"Signal, Logits & TTA Stability Analysis — {img_path.name}", fontsize=13, fontweight="bold")
    gs2 = fig2.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    # Panel A: RGB Histograms
    ax_rgb = fig2.add_subplot(gs2[0, 0])
    for ch_idx, (ch_name, ch_color) in enumerate([("Red", "#dc2626"), ("Green", "#16a34a"), ("Blue", "#2563eb")]):
        hist, bins = np.histogram(orig_arr[:, :, ch_idx].ravel(), bins=64, range=(0, 255), density=True)
        ax_rgb.plot(bins[:-1], hist, color=ch_color, label=f"{ch_name} (μ={rgb_means[ch_idx]:.0f})", linewidth=1.8)
    ax_rgb.set_title("A. RGB Pixel Intensity Distribution")
    ax_rgb.set_xlabel("Pixel Value (0–255)")
    ax_rgb.set_ylabel("Density")
    ax_rgb.legend()
    ax_rgb.grid(alpha=0.25)

    # Panel B: HSV Hue Histogram with Foliage Gate Band
    ax_hsv = fig2.add_subplot(gs2[0, 1])
    h_hist, h_bins = np.histogram(hsv_arr[:, :, 0].ravel(), bins=64, range=(0, 255), density=True)
    ax_hsv.plot(h_bins[:-1], h_hist, color="#15803d", linewidth=1.8, label="Hue Distribution")
    ax_hsv.axvspan(18, 115, color="#86efac", alpha=0.35, label="Foliage Gate Band (18–115)")
    ax_hsv.set_title(f"B. HSV Hue Distribution (Foliage = {foliage_ratio:.1%})")
    ax_hsv.set_xlabel("Hue (0–255)")
    ax_hsv.set_ylabel("Density")
    ax_hsv.legend()
    ax_hsv.grid(alpha=0.25)

    # Panel C: Raw Logits for Top-10 Classes
    ax_log = fig2.add_subplot(gs2[1, 0])
    logit_vals = [item["mean_logit"] for item in top10_rev]
    ax_log.barh(labels10, logit_vals, color="#0f766e")
    ax_log.axvline(0, color="#64748b", linewidth=0.8, linestyle="--")
    ax_log.set_title("C. Raw Mean Logits (Pre-Softmax) for Top-10 Classes")
    ax_log.set_xlabel("Logit Score")
    for idx_l, val_l in enumerate(logit_vals):
        ax_log.text(val_l + (0.15 if val_l >= 0 else -0.15), idx_l, f"{val_l:+.2f}", va="center", ha="left" if val_l >= 0 else "right", fontsize=8)

    # Panel D: TTA View × Top-8 Class Probability Heatmap
    ax_hm = fig2.add_subplot(gs2[1, 1])
    top8_indices = [int(i) for i in top10_idx[:8]]
    hm_matrix = probs_batch[:, top8_indices].cpu().numpy() * 100.0  # (5, 8)
    im = ax_hm.imshow(hm_matrix, cmap="YlGn", aspect="auto", vmin=0, vmax=max(50.0, float(hm_matrix.max())))
    ax_hm.set_xticks(range(len(top8_indices)))
    ax_hm.set_xticklabels([classes[i].replace("___", "\n").replace("_", " ") for i in top8_indices], rotation=35, ha="right", fontsize=7.5)
    ax_hm.set_yticks(range(len(TTA_VIEW_NAMES)))
    ax_hm.set_yticklabels([f"View {i+1}" for i in range(len(TTA_VIEW_NAMES))], fontsize=8.5)
    ax_hm.set_title("D. 5-View TTA Confidence Matrix (%)")
    for r in range(hm_matrix.shape[0]):
        for c in range(hm_matrix.shape[1]):
            val = hm_matrix[r, c]
            ax_hm.text(c, r, f"{val:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if val > 45 else "black")
    fig2.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    signal_path = out_dir / f"{stem}_signal_and_logits.png"
    fig2.savefig(signal_path, bbox_inches="tight")

    # ── PLOT 3: Full CNN Layer Progression & Top-8 Channels ──────────────────
    n_blocks = len(blocks_info)
    n_ch = len(top_channels)
    cols3 = max(n_blocks, n_ch, 1)
    fig3, axes3 = plt.subplots(3, cols3, figsize=(2.6 * cols3, 9.0), dpi=130)
    fig3.suptitle(f"CNN Layer-by-Layer Feature Progression & Top Channels — {img_path.name}", fontsize=13, fontweight="bold")

    for col in range(cols3):
        # Row 0: All CNN feature blocks
        ax_b = axes3[0, col]
        if col < n_blocks:
            b = blocks_info[col]
            ax_b.imshow(b["spatial_map"], cmap="inferno")
            ax_b.set_title(f"{b['block']}\n{b['shape'][0]}ch {b['shape'][1]}x{b['shape'][2]}", fontsize=8)
        ax_b.axis("off")

        # Row 1: Top-8 highest-activating final-block channels
        ax_c = axes3[1, col]
        if col < n_ch:
            ch_idx, ch_mean, ch_map = top_channels[col]
            ax_c.imshow(ch_map, cmap="viridis")
            ax_c.set_title(f"Final Ch #{ch_idx}\nmean={ch_mean:+.2f}", fontsize=8)
        ax_c.axis("off")

        # Hide Row 2 individual axes — we'll replace Row 2 with two wide summary charts
        axes3[2, col].axis("off")

    gs3_bottom = fig3.add_gridspec(3, 2, hspace=0.45, wspace=0.25)
    ax_stats = fig3.add_subplot(gs3_bottom[2, 0])
    b_names = [b["block"].replace("features", "F") for b in blocks_info]
    ax_stats.plot(b_names, [b["mean"] for b in blocks_info], marker="o", label="Mean Activation", color="#2563eb")
    ax_stats.plot(b_names, [b["std"] for b in blocks_info], marker="s", label="Std Dev", color="#16a34a")
    ax_stats.set_title("Layer-Wise Activation Mean & Std")
    ax_stats.set_ylabel("Activation Value")
    ax_stats.legend(fontsize=8)
    ax_stats.grid(alpha=0.25)

    ax_sparse = fig3.add_subplot(gs3_bottom[2, 1])
    ax_sparse.bar(b_names, [b["sparsity"] * 100 for b in blocks_info], color="#d97706")
    ax_sparse.set_title("Layer-Wise Activation Sparsity (% |act| < 1e-3)")
    ax_sparse.set_ylabel("Sparsity (%)")
    ax_sparse.set_ylim(0, 100)
    ax_sparse.grid(axis="y", alpha=0.25)

    cnn_layers_path = out_dir / f"{stem}_cnn_layers.png"
    fig3.savefig(cnn_layers_path, bbox_inches="tight")

    # ── PLOT 4: TTA Input Views + Top-1 vs Top-2 Grad-CAM Comparison ─────────
    fig4, axes4 = plt.subplots(2, 5, figsize=(17, 7.5), dpi=130)
    fig4.suptitle(f"TTA Input Views & Top-1 vs Top-2 Grad-CAM — {img_path.name}", fontsize=13, fontweight="bold")

    for col in range(5):
        ax_top = axes4[0, col]
        view_rgb = _denormalize_tensor(tta_tensors[col], predictor.architecture)
        ax_top.imshow(view_rgb)
        short_lbl = tta_view_summaries[col]["label"].split("___")[-1].replace("_", " ")
        ax_top.set_title(
            f"{TTA_VIEW_NAMES[col]}\n{short_lbl} ({tta_view_summaries[col]['confidence']:.1%})",
            fontsize=8.5,
        )
        ax_top.axis("off")

        ax_bot = axes4[1, col]
        if col == 0 and cam_top1 is not None:
            ax_bot.imshow(cam_top1, cmap="jet")
            ax_bot.set_title(f"Raw Grad-CAM Top-1\n({cam_top1.shape[0]}x{cam_top1.shape[1]})", fontsize=8.5)
        elif col == 1 and cam_top1 is not None:
            ax_bot.imshow(_overlay_cam(orig_arr, cam_top1, orig_image.size))
            ax_bot.set_title(f"Overlay Top-1\n{result.label.split('___')[-1].replace('_', ' ')}", fontsize=8.5)
        elif col == 2 and cam_top2 is not None:
            ax_bot.imshow(cam_top2, cmap="jet")
            ax_bot.set_title(f"Raw Grad-CAM Top-2\n({cam_top2.shape[0]}x{cam_top2.shape[1]})", fontsize=8.5)
        elif col == 3 and cam_top2 is not None:
            ax_bot.imshow(_overlay_cam(orig_arr, cam_top2, orig_image.size))
            ax_bot.set_title(f"Overlay Top-2\n{top2_label.split('___')[-1].replace('_', ' ')}", fontsize=8.5)
        elif col == 4 and cam_top1 is not None and cam_top2 is not None:
            diff = np.abs(cam_top1 - cam_top2)
            ax_bot.imshow(diff, cmap="magma")
            ax_bot.set_title("Attention Diff\n|Top-1 - Top-2|", fontsize=8.5)
        ax_bot.axis("off")

    internals_path = out_dir / f"{stem}_internals.png"
    fig4.savefig(internals_path, bbox_inches="tight")

    # ── Save Structured JSON & Text Logs ─────────────────────────────────────
    json_path = out_dir / f"{stem}_flow_log.json"
    text_log_path = out_dir / f"{stem}_flow.log"

    log("\n[Outputs Saved]")
    log(f"  - Dashboard Plot       : {dashboard_path}")
    log(f"  - Signal & Logits Plot : {signal_path}")
    log(f"  - CNN Layers Plot      : {cnn_layers_path}")
    log(f"  - Internals & CAM Plot : {internals_path}")
    log(f"  - Text Trace Log       : {text_log_path}")
    log(f"  - JSON Trace Log       : {json_path}")
    log("=" * 78)

    log_payload = {
        "image": str(img_path),
        "size_px": list(orig_image.size),
        "model_mode": model_mode,
        "architecture": predictor.architecture,
        "total_params": total_params,
        "foliage_ratio": round(foliage_ratio, 4),
        "rgb_means": [round(float(x), 2) for x in rgb_means],
        "rgb_stds": [round(float(x), 2) for x in rgb_stds],
        "channel_variances": [round(v, 2) for v in channel_vars],
        "hsv_means": [round(float(x), 2) for x in hsv_means],
        "ensemble_entropy_bits": round(ensemble_entropy, 4),
        "tta_views": tta_view_summaries,
        "cnn_blocks": [{k: v for k, v in b.items() if k != "spatial_map"} for b in blocks_info],
        "top_final_channels": [{"channel": ch, "mean_activation": round(val, 4)} for ch, val, _ in top_channels],
        "prediction": {
            "label": result.label,
            "confidence": result.confidence,
            "crop_filter_applied": result.crop_filter_applied,
            "top10": top10,
            "all_crops": [{"crop": c, "probability": round(v, 4)} for c, v in all_crops],
        },
        "quality_gate": {
            "is_valid_plant": is_valid_plant,
            "warnings": warnings,
        },
        "precautions": precautions,
        "elapsed_ms": round(elapsed_ms, 2),
        "outputs": {
            "dashboard_plot": str(dashboard_path),
            "signal_and_logits_plot": str(signal_path),
            "cnn_layers_plot": str(cnn_layers_path),
            "internals_plot": str(internals_path),
            "text_log": str(text_log_path),
            "json_log": str(json_path),
        },
    }
    json_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")
    text_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if show:
        plt.show()
    else:
        for f in (fig1, fig2, fig3, fig4):
            plt.close(f)

    return log_payload


def inspect_multi_leaf_flow(
    image_path: str | Path,
    output_dir: str | Path = "artifacts/flow_debug",
    crop_filter: str | None = None,
    max_workers: int = 4,
    max_leaves: int = 9,
    show: bool = False,
) -> dict:
    """Run the YOLO-World + threaded multi-leaf pipeline locally, log phases, and save plots."""
    import base64
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Image not found: {img_path}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = img_path.stem

    raw_bytes = img_path.read_bytes()
    orig_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    log_lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        log_lines.append(msg)

    log("=" * 78)
    log(f"[PhytoSync Multi-Leaf Pipeline Inspector] Image: {img_path}")
    log("=" * 78)

    result = run_multi_leaf_pipeline(
        raw_bytes,
        crop_filter=crop_filter,
        max_workers=max_workers,
        max_leaves=max_leaves,
    )

    log("\n[Stage 1: Leaf Detection, Anomaly Triage & Studio Cropping]")
    log(f"  - Pipeline Mode  : {result['pipeline_mode']}")
    log(f"  - Fallback Frame : {result['fallback_full_frame']}")
    triage = result.get("triage", {})
    log(
        f"  - Triage Filter  : scanned={triage.get('total_candidates_scanned', result['total_leaves_detected'])} "
        f"-> selected={triage.get('selected_for_ai', result['total_leaves_detected'])} "
        f"(skipped={triage.get('skipped_by_triage', 0)})"
    )
    log(f"  - Detection Time : {result['detection_ms']:.1f} ms")

    log(f"\n[Stage 2: Threaded Dual-View Classification ({result['threads_used']} workers, {result.get('total_cuts_classified', len(result['leaves']))} cuts)]")
    for leaf in result["leaves"]:
        pred = leaf["prediction"]
        lbl = pred.get("label", "Error")
        conf = float(pred.get("confidence", 0.0))
        anom = float(leaf.get("anomaly_score", 0.0))
        reasons = ",".join(leaf.get("anomaly_reasons", []))
        dv = leaf.get("dual_view") or {}
        rel = dv.get("relation", "solid_only")
        s_lbl = str(dv.get("solid_label", "")).split("___")[-1]
        n_lbl = str(dv.get("natural_label", "") or "").split("___")[-1]
        log(
            f"  - Leaf #{leaf['leaf_index']:<2d} anomaly={anom:.2f} [{reasons}] det={leaf['det_confidence']:.2%} "
            f"time={leaf['elapsed_ms']:.1f}ms | solid={s_lbl}({dv.get('solid_confidence', 0.0):.0%}) "
            f"nat={n_lbl}({dv.get('natural_confidence', 0.0):.0%}) [{rel}] -> FINAL: {lbl} ({conf:.2%})"
        )

    log("\n[Stage 3: Plant Health Summary]")
    log(f"  - Healthy        : {result['healthy_count']}")
    log(f"  - Diseased       : {result['diseased_count']}")
    log(f"  - Unclear        : {result['unclear_count']}")
    if result["disease_breakdown"]:
        log("  - Breakdown      : " + ", ".join(f"{k}: {v}" for k, v in result["disease_breakdown"].items()))
    log(f"  - Total Time     : {result['total_ms']:.1f} ms")

    annotated_bytes = base64.b64decode(result["annotated_image_b64"])
    annotated_img = Image.open(io.BytesIO(annotated_bytes)).convert("RGB")
    annotated_path = out_dir / f"{stem}_multileaf_annotated.jpg"
    annotated_path.write_bytes(annotated_bytes)

    # Plot 1: Multi-leaf overview
    fig1 = plt.figure(figsize=(16, 9.5), dpi=130)
    fig1.suptitle(
        f"PhytoSync Multi-Leaf Pipeline — {img_path.name}  |  Leaves: {result['total_leaves_detected']}  "
        f"(Healthy: {result['healthy_count']}, Diseased: {result['diseased_count']}, Unclear: {result['unclear_count']})",
        fontsize=12.5,
        fontweight="bold",
    )
    gs1 = fig1.add_gridspec(2, 2, hspace=0.32, wspace=0.22)

    ax_orig = fig1.add_subplot(gs1[0, 0])
    ax_orig.imshow(orig_image)
    ax_orig.set_title(f"1. Original Image ({orig_image.width}x{orig_image.height})")
    ax_orig.axis("off")

    ax_ann = fig1.add_subplot(gs1[0, 1])
    ax_ann.imshow(annotated_img)
    ax_ann.set_title(f"2. YOLO-World Detections & Status ({result['threads_used']} threads)")
    ax_ann.axis("off")

    ax_sum = fig1.add_subplot(gs1[1, 0])
    counts = [result["healthy_count"], result["diseased_count"], result["unclear_count"]]
    cats = ["Healthy", "Diseased", "Unclear"]
    colors = ["#16a34a", "#dc2626", "#94a3b8"]
    ax_sum.bar(cats, counts, color=colors)
    ax_sum.set_title("3. Leaf Health Summary")
    ax_sum.set_ylabel("Leaf Count")
    for idx_s, val_s in enumerate(counts):
        ax_sum.text(idx_s, val_s + 0.05, str(val_s), ha="center", va="bottom", fontsize=9)

    ax_lat = fig1.add_subplot(gs1[1, 1])
    leaf_labels = [f"Leaf #{l['leaf_index']}" for l in result["leaves"]]
    leaf_confs = [float(l["prediction"].get("confidence", 0.0)) * 100 for l in result["leaves"]]
    leaf_ms = [float(l["elapsed_ms"]) for l in result["leaves"]]
    x_pos = np.arange(len(leaf_labels))
    ax_lat.bar(x_pos, leaf_confs, color="#286543", label="Confidence (%)")
    ax_lat.set_xticks(x_pos)
    ax_lat.set_xticklabels(leaf_labels, rotation=25, ha="right", fontsize=8.5)
    ax_lat.set_ylim(0, 108)
    ax_lat.set_ylabel("Confidence (%)")
    ax_lat.set_title("4. Per-Leaf Confidence & Thread Latency")
    ax_lat_t = ax_lat.twinx()
    ax_lat_t.plot(x_pos, leaf_ms, color="#d97706", marker="o", linewidth=1.8, label="Latency (ms)")
    ax_lat_t.set_ylabel("Thread Time (ms)")

    overview_path = out_dir / f"{stem}_multileaf_overview.png"
    fig1.savefig(overview_path, bbox_inches="tight")

    # Plot 2: Dual-View Cropped leaves grid (Solid + Natural side-by-side -> up to 18 cuts)
    n_leaves = len(result["leaves"])
    has_natural = any(bool(l.get("natural_crop_b64")) for l in result["leaves"])
    if has_natural:
        pair_cols = min(3, max(1, n_leaves))
        cols = pair_cols * 2
        rows = max(1, (n_leaves + pair_cols - 1) // pair_cols)
        fig2, axes2 = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.5 * rows), dpi=130)
        fig2.suptitle(
            f"Dual-View Leaf Cuts (Solid + Natural = {result.get('total_cuts_classified', n_leaves * 2)} cuts) — {img_path.name}",
            fontsize=12.5,
            fontweight="bold",
        )
        axes_flat = np.atleast_1d(axes2).ravel()
        for i, ax in enumerate(axes_flat):
            leaf_idx = i // 2
            is_nat = (i % 2) == 1
            if leaf_idx < n_leaves:
                leaf = result["leaves"][leaf_idx]
                dv = leaf.get("dual_view") or {}
                pred = leaf["prediction"]
                if not is_nat:
                    img_b64 = leaf.get("crop_b64")
                    view_lbl = str(dv.get("solid_label", pred.get("label", ""))).split("___")[-1].replace("_", " ")
                    view_conf = float(dv.get("solid_confidence", pred.get("confidence", 0.0)))
                    title = f"Leaf #{leaf['leaf_index']} [Solid]\n{view_lbl} ({view_conf:.1%})"
                else:
                    img_b64 = leaf.get("natural_crop_b64") or leaf.get("crop_b64")
                    view_lbl = str(dv.get("natural_label") or pred.get("label", "")).split("___")[-1].replace("_", " ")
                    view_conf = float(dv.get("natural_confidence", pred.get("confidence", 0.0)))
                    final_lbl = str(pred.get("label", "")).split("___")[-1].replace("_", " ")
                    final_conf = float(pred.get("confidence", 0.0))
                    title = f"Leaf #{leaf['leaf_index']} [Natural]\n{view_lbl} ({view_conf:.1%}) -> {final_lbl} ({final_conf:.0%})"
                if img_b64:
                    crop_img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
                else:
                    x1, y1, x2, y2 = leaf["bbox"]
                    crop_img = orig_image.crop((x1, y1, x2, y2))
                ax.imshow(crop_img)
                ax.set_title(title, fontsize=8.0)
            ax.axis("off")
    else:
        cols = min(4, max(1, n_leaves))
        rows = max(1, (n_leaves + cols - 1) // cols)
        fig2, axes2 = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows), dpi=130)
        fig2.suptitle(f"Cropped Leaves Fed to Classifier Threads — {img_path.name}", fontsize=12.5, fontweight="bold")
        axes_flat = np.atleast_1d(axes2).ravel()
        for i, ax in enumerate(axes_flat):
            if i < n_leaves:
                leaf = result["leaves"][i]
                if leaf.get("crop_b64"):
                    crop_img = Image.open(io.BytesIO(base64.b64decode(leaf["crop_b64"]))).convert("RGB")
                else:
                    x1, y1, x2, y2 = leaf["bbox"]
                    crop_img = orig_image.crop((x1, y1, x2, y2))
                pred = leaf["prediction"]
                short_lbl = str(pred.get("label", "")).split("___")[-1].replace("_", " ")
                conf = float(pred.get("confidence", 0.0))
                ax.imshow(crop_img)
                ax.set_title(f"Leaf #{leaf['leaf_index']} (det {leaf['det_confidence']:.0%})\n{short_lbl} ({conf:.1%})", fontsize=8.5)
            ax.axis("off")

    crops_path = out_dir / f"{stem}_multileaf_crops.png"
    fig2.tight_layout(rect=[0, 0, 1, 0.90])
    fig2.savefig(crops_path, bbox_inches="tight")

    json_path = out_dir / f"{stem}_multileaf_log.json"
    text_log_path = out_dir / f"{stem}_multileaf.log"

    log("\n[Outputs Saved]")
    log(f"  - Annotated Image : {annotated_path}")
    log(f"  - Overview Plot   : {overview_path}")
    log(f"  - Crops Grid Plot : {crops_path}")
    log(f"  - Text Trace Log  : {text_log_path}")
    log(f"  - JSON Trace Log  : {json_path}")
    log("=" * 78)

    json_payload = {k: v for k, v in result.items() if k != "annotated_image_b64"}
    json_payload["leaves"] = [
        {k: v for k, v in l.items() if k not in ("crop_b64", "natural_crop_b64")}
        for l in result["leaves"]
    ]
    json_payload["outputs"] = {
        "annotated_image": str(annotated_path),
        "overview_plot": str(overview_path),
        "crops_plot": str(crops_path),
        "text_log": str(text_log_path),
        "json_log": str(json_path),
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    text_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    if show:
        plt.show()
    else:
        plt.close(fig1)
        plt.close(fig2)

    return json_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and visualize local PhytoSync leaf-disease detection phases.")
    parser.add_argument("--image", required=True, help="Path to a leaf image file.")
    parser.add_argument("--output-dir", default="artifacts/flow_debug", help="Directory to save plots and JSON/text logs.")
    parser.add_argument("--crop", default=None, help="Optional crop filter (e.g. tomato, potato, apple).")
    parser.add_argument("--multi-leaf", action="store_true", help="Run YOLO-World + threaded multi-leaf pipeline instead of single-leaf inspection.")
    parser.add_argument("--workers", type=int, default=4, help="Worker threads for multi-leaf pipeline.")
    parser.add_argument("--max-leaves", type=int, default=9, help="Maximum leaves (each gets 2 cuts: solid + natural = 18 cuts).")
    parser.add_argument("--show", action="store_true", help="Open interactive matplotlib windows.")
    args = parser.parse_args()
    if args.multi_leaf:
        inspect_image_flow(args.image, output_dir=args.output_dir, crop_filter=args.crop, show=False)
        inspect_multi_leaf_flow(
            args.image,
            output_dir=args.output_dir,
            crop_filter=args.crop,
            max_workers=args.workers,
            max_leaves=args.max_leaves,
            show=args.show,
        )
    else:
        inspect_image_flow(args.image, output_dir=args.output_dir, crop_filter=args.crop, show=args.show)


if __name__ == "__main__":
    main()
