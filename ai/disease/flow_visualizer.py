"""Rich matplotlib visualizers mirroring every internal phase and study of PhytoSync's multi-leaf pipeline."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _short_disease(label: str) -> str:
    return str(label or "Unknown").split("___")[-1].replace("_", " ")


def _decode_b64_rgb(b64_str: str) -> np.ndarray | None:
    if not b64_str:
        return None
    img = Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")
    return np.array(img)


def _select_representative_leaves(leaves: list[dict], limit: int = 4) -> list[dict]:
    """Prioritize outliers, diseased leaves, and high-anomaly leaves for detailed strip inspection."""
    def _priority(item: dict) -> tuple[int, float, float]:
        is_outlier = 1 if item.get("consensus_warning") else 0
        lbl = str(item.get("prediction", {}).get("label", ""))
        is_diseased = 1 if ("healthy" not in lbl.lower() and "Unclear" not in lbl) else 0
        sev_pct = float((item.get("severity") or {}).get("severity_pct", 0.0))
        anom = float(item.get("anomaly_score", 0.0))
        return (is_outlier * 2 + is_diseased, sev_pct, anom)

    ordered = sorted(leaves, key=_priority, reverse=True)
    return ordered[:limit]


def _render_severity_overlay(vis_data: dict) -> np.ndarray:
    """Create a color-coded spatial lesion overlay on the isolated solid leaf crop."""
    rgb = vis_data["solid_rgb"].copy()
    valid = vis_data["valid"]
    chlor = vis_data["chlorosis"]
    nec_ab = vis_data["necrotic_ab"]
    dark_nec = vis_data["dark_necrosis"]

    overlay = rgb.copy()
    # Healthy foliage tint (soft emerald outline boost)
    healthy_px = valid & ~(chlor | nec_ab | dark_nec)
    overlay[healthy_px] = np.clip(0.82 * overlay[healthy_px] + 0.18 * np.array([34, 197, 94]), 0, 255).astype(np.uint8)
    # Chlorosis -> vivid yellow
    overlay[chlor] = np.clip(0.35 * overlay[chlor] + 0.65 * np.array([250, 204, 21]), 0, 255).astype(np.uint8)
    # Red/brown necrosis -> bright orange-red
    overlay[nec_ab] = np.clip(0.30 * overlay[nec_ab] + 0.70 * np.array([249, 115, 22]), 0, 255).astype(np.uint8)
    # Dark/dead necrosis -> deep crimson
    overlay[dark_nec] = np.clip(0.25 * overlay[dark_nec] + 0.75 * np.array([185, 28, 28]), 0, 255).astype(np.uint8)
    return overlay


def save_multileaf_overview_and_crops(
    plt,
    result: dict,
    orig_image: Image.Image,
    annotated_img: Image.Image,
    out_dir: Path,
    stem: str,
    image_name: str,
) -> tuple[Path, Path]:
    """Save upgraded overview dashboard and dual-view crops comparison matrix."""
    field_sev = result.get("field_severity") or {}
    consensus = result.get("consensus") or {}
    env_ctx = result.get("field_context")

    # ── PLOT A: Multi-Leaf Overview Dashboard ───────────────────────────────
    fig1 = plt.figure(figsize=(18, 10.5), dpi=135)
    sev_str = f" | Avg Severity: {field_sev.get('avg_severity_pct', 0):.1f}% ({field_sev.get('field_grade', 'N/A')})" if field_sev else ""
    fig1.suptitle(
        f"PhytoSync Multi-Leaf Overview -- {image_name}  |  Leaves: {result['total_leaves_detected']}  "
        f"(Healthy: {result['healthy_count']}, Diseased: {result['diseased_count']}, Unclear: {result['unclear_count']}){sev_str}",
        fontsize=12.5,
        fontweight="bold",
    )
    gs1 = fig1.add_gridspec(2, 3, hspace=0.34, wspace=0.24)

    ax_orig = fig1.add_subplot(gs1[0, 0])
    ax_orig.imshow(orig_image)
    ax_orig.set_title(f"1. Raw Field Input ({orig_image.width}x{orig_image.height})")
    ax_orig.axis("off")

    ax_ann = fig1.add_subplot(gs1[0, 1:3])
    ax_ann.imshow(annotated_img)
    ax_ann.set_title(
        f"2. Detections, M3 Severity & M4 Consensus Overlay ({result['threads_used']} threads, "
        f"{result.get('total_cuts_classified', len(result['leaves']))} dual-view cuts)"
    )
    ax_ann.axis("off")

    ax_sum = fig1.add_subplot(gs1[1, 0])
    counts = [result["healthy_count"], result["diseased_count"], result["unclear_count"]]
    cats = ["Healthy", "Diseased", "Unclear"]
    ax_sum.bar(cats, counts, color=["#16a34a", "#dc2626", "#94a3b8"])
    ax_sum.set_title("3. Leaf Health Distribution")
    ax_sum.set_ylabel("Leaf Count")
    ax_sum.set_ylim(0, max(1, max(counts) + 1.2))
    for idx_s, val_s in enumerate(counts):
        ax_sum.text(idx_s, val_s + 0.08, str(val_s), ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax_sum.grid(axis="y", alpha=0.25)

    ax_lat = fig1.add_subplot(gs1[1, 1])
    leaves = result["leaves"]
    leaf_labels = [f"#{l['leaf_index']}" for l in leaves]
    x_pos = np.arange(len(leaf_labels))
    solid_confs = [float((l.get("dual_view") or {}).get("solid_confidence", l["prediction"].get("confidence", 0.0))) * 100 for l in leaves]
    nat_confs = [float((l.get("dual_view") or {}).get("natural_confidence", 0.0)) * 100 for l in leaves]
    final_confs = [float(l["prediction"].get("confidence", 0.0)) * 100 for l in leaves]
    leaf_ms = [float(l["elapsed_ms"]) for l in leaves]

    w = 0.27
    ax_lat.bar(x_pos - w, solid_confs, width=w, color="#15803d", alpha=0.85, label="Solid Cut %")
    ax_lat.bar(x_pos, nat_confs, width=w, color="#0284c7", alpha=0.85, label="Natural Cut %")
    ax_lat.bar(x_pos + w, final_confs, width=w, color="#1e293b", alpha=0.90, label="Fused Final %")
    ax_lat.set_xticks(x_pos)
    ax_lat.set_xticklabels(leaf_labels, fontsize=8.5)
    ax_lat.set_ylim(0, 112)
    ax_lat.set_ylabel("Confidence (%)")
    ax_lat.set_title("4. Dual-View Confidence & Thread Latency")
    ax_lat.legend(loc="upper left", fontsize=7.5, ncol=3)
    ax_lat_t = ax_lat.twinx()
    ax_lat_t.plot(x_pos, leaf_ms, color="#d97706", marker="o", linewidth=1.7, label="Latency (ms)")
    ax_lat_t.set_ylabel("Thread Latency (ms)", color="#b45309")

    # KPI Summary Card
    ax_kpi = fig1.add_subplot(gs1[1, 2])
    ax_kpi.axis("off")
    triage = result.get("triage") or {}
    diag = result.get("diagnostics") or {}
    rels = result.get("dual_view_relations") or {}
    rel_lines = ", ".join(f"{k}:{v}" for k, v in rels.items()) or "none"
    cons_txt = (
        f"{consensus.get('consensus_crop')} ({consensus.get('consensus_ratio', 0):.0%}, outliers={consensus.get('outliers_count', 0)})"
        if consensus.get("consensus_reached")
        else f"No consensus (top={consensus.get('leading_crop', 'N/A')} {consensus.get('consensus_ratio', 0):.0%})"
    )
    env_txt = (
        f"T={env_ctx.get('temperature_c')}C, H={env_ctx.get('humidity_pct')}%, Rain48h={env_ctx.get('rain_last_48h')} "
        f"(adj={env_ctx.get('leaves_prior_adjusted')})"
        if env_ctx
        else "None (use --temp / --humidity / --rain)"
    )
    card_lines = [
        "5. PIPELINE TELEMETRY & FIELD KPI CARD",
        "-" * 44,
        f"Pipeline Mode    : {result['pipeline_mode']}",
        f"Detection Source : {diag.get('detection_source', 'yolo_world')} (raw YOLO={diag.get('raw_yolo_boxes', '?')})",
        f"M1 Fruit Guard   : {diag.get('rejected_count', 0)} non-leaf/fruit rejected",
        f"Triage Funnel    : {triage.get('total_candidates_scanned', 0)} scanned -> {triage.get('selected_for_ai', 0)} AI ({triage.get('skipped_by_triage', 0)} skipped)",
        f"Dual-View Cuts   : {result.get('total_cuts_classified', 0)} total ({rel_lines})",
        f"M3 Field Severity: {field_sev.get('avg_severity_pct', 0):.1f}% avg / {field_sev.get('max_severity_pct', 0):.1f}% max [{field_sev.get('field_grade', 'N/A')}]",
        f"M4 Consensus     : {cons_txt}",
        f"M6 Env Context   : {env_txt}",
        f"Timing           : Det {result.get('detection_ms', 0):.0f}ms | Cls {result.get('classification_ms', 0):.0f}ms | Total {result.get('total_ms', 0):.0f}ms",
    ]
    ax_kpi.text(
        0.02, 0.96, "\n".join(card_lines),
        transform=ax_kpi.transAxes, va="top", ha="left",
        fontsize=8.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    overview_path = out_dir / f"{stem}_multileaf_overview.png"
    fig1.savefig(overview_path, bbox_inches="tight")
    plt.close(fig1)

    # ── PLOT B: Dual-View 18-Cut Crops Comparison Grid ──────────────────────
    n_leaves = len(leaves)
    has_natural = any(bool(l.get("natural_crop_b64")) for l in leaves)
    if has_natural:
        pair_cols = min(3, max(1, n_leaves))
        cols = pair_cols * 2
        rows = max(1, (n_leaves + pair_cols - 1) // pair_cols)
        fig2, axes2 = plt.subplots(rows, cols, figsize=(3.25 * cols, 3.65 * rows), dpi=135)
        fig2.suptitle(
            f"Dual-View Leaf Cuts (Solid + Natural = {result.get('total_cuts_classified', n_leaves * 2)} cuts) -- {image_name}",
            fontsize=13,
            fontweight="bold",
        )
        axes_flat = np.atleast_1d(axes2).ravel()
        rel_colors = {
            "consensus_agreement": "#16a34a",
            "same_crop_disease_fusion": "#0284c7",
            "natural_only_rescue": "#7c3aed",
            "cross_crop_conflict": "#ea580c",
            "solid_only_fallback": "#64748b",
            "both_unclear": "#94a3b8",
        }
        for i, ax in enumerate(axes_flat):
            leaf_idx = i // 2
            is_nat = (i % 2) == 1
            if leaf_idx < n_leaves:
                leaf = leaves[leaf_idx]
                dv = leaf.get("dual_view") or {}
                pred = leaf["prediction"]
                sev = leaf.get("severity") or {}
                rel = dv.get("relation", "solid_only")
                border_col = rel_colors.get(rel, "#475569")
                if not is_nat:
                    crop_arr = _decode_b64_rgb(leaf.get("crop_b64", ""))
                    view_lbl = _short_disease(dv.get("solid_label", pred.get("label", "")))
                    view_conf = float(dv.get("solid_confidence", pred.get("confidence", 0.0)))
                    title = f"#{leaf['leaf_index']} [SOLID] | {view_lbl}\nConf: {view_conf:.1%} | Sev: {sev.get('severity_pct', 0):.1f}%"
                else:
                    crop_arr = _decode_b64_rgb(leaf.get("natural_crop_b64") or leaf.get("crop_b64", ""))
                    view_lbl = _short_disease(dv.get("natural_label") or pred.get("label", ""))
                    view_conf = float(dv.get("natural_confidence", pred.get("confidence", 0.0)))
                    final_lbl = _short_disease(pred.get("label", ""))
                    final_conf = float(pred.get("confidence", 0.0))
                    title = f"#{leaf['leaf_index']} [NATURAL] | {view_lbl} ({view_conf:.1%})\n[{rel}] -> {final_lbl} ({final_conf:.1%})"
                if crop_arr is not None:
                    ax.imshow(crop_arr)
                ax.set_title(title, fontsize=7.8, color="#0f172a")
                for spine in ax.spines.values():
                    spine.set_edgecolor(border_col)
                    spine.set_linewidth(2.4)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                ax.axis("off")
    else:
        cols = min(4, max(1, n_leaves))
        rows = max(1, (n_leaves + cols - 1) // cols)
        fig2, axes2 = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows), dpi=135)
        fig2.suptitle(f"Cropped Leaves Fed to Classifier Threads -- {image_name}", fontsize=12.5, fontweight="bold")
        axes_flat = np.atleast_1d(axes2).ravel()
        for i, ax in enumerate(axes_flat):
            if i < n_leaves:
                leaf = leaves[i]
                crop_arr = _decode_b64_rgb(leaf.get("crop_b64", ""))
                if crop_arr is not None:
                    ax.imshow(crop_arr)
                pred = leaf["prediction"]
                ax.set_title(
                    f"Leaf #{leaf['leaf_index']} (det {leaf['det_confidence']:.0%})\n{_short_disease(pred.get('label', ''))} ({float(pred.get('confidence', 0)):.1%})",
                    fontsize=8.5,
                )
            ax.axis("off")

    crops_path = out_dir / f"{stem}_multileaf_crops.png"
    fig2.tight_layout(rect=[0, 0, 1, 0.92])
    fig2.savefig(crops_path, bbox_inches="tight")
    plt.close(fig2)
    return overview_path, crops_path


def save_pipeline_journey_figure(
    plt,
    result: dict,
    out_dir: Path,
    stem: str,
    image_name: str,
) -> Path:
    """Plot 3: End-to-End Funnel + Timing Waterfall + Phase-by-Phase Leaf Isolation Strips."""
    diag = result.get("diagnostics") or {}
    triage = result.get("triage") or {}
    leaves = result["leaves"]
    rep_leaves = _select_representative_leaves(leaves, limit=4)
    inter_map = diag.get("leaf_intermediates") or {}

    n_rows = max(1, len(rep_leaves))
    fig = plt.figure(figsize=(19, 4.4 + 2.75 * n_rows), dpi=135)
    fig.suptitle(
        f"Phase-by-Phase Pipeline Mirror (Funnel, Timing & Leaf Transformations) -- {image_name}",
        fontsize=13.5,
        fontweight="bold",
    )

    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.85 * n_rows], hspace=0.28)
    top_gs = outer[0].subgridspec(1, 2, wspace=0.25)

    # Panel 1: Pipeline Gate Funnel
    ax_fun = fig.add_subplot(top_gs[0, 0])
    scanned = int(triage.get("total_candidates_scanned", len(leaves)))
    rejected = int(diag.get("rejected_count", 0))
    raw_total = max(scanned + rejected, int(diag.get("raw_yolo_boxes", scanned + rejected)))
    selected = int(triage.get("selected_for_ai", len(leaves)))
    total_cuts = int(result.get("total_cuts_classified", selected))
    valid_final = int(result["healthy_count"] + result["diseased_count"])

    stages = [
        "1. Raw Detections\n(YOLO-World / OpenCV)",
        f"2. M1 Fruit Guard Passed\n(Rejected={rejected})",
        f"3. Anomaly Triage Top-K\n(Skipped={triage.get('skipped_by_triage', 0)})",
        "4. Dual-View Cuts\n(Solid + Natural BG)",
        f"5. Valid Plant Outputs\n(Healthy={result['healthy_count']}, Dis={result['diseased_count']})",
    ]
    vals = [raw_total, scanned, selected, total_cuts, valid_final]
    colors = ["#475569", "#0ea5e9", "#2563eb", "#7c3aed", "#16a34a"]
    y_idx = np.arange(len(stages))[::-1]
    ax_fun.barh(y_idx, vals, color=colors, height=0.58)
    ax_fun.set_yticks(y_idx)
    ax_fun.set_yticklabels(stages, fontsize=8.5)
    ax_fun.set_xlim(0, max(1, max(vals) * 1.25))
    ax_fun.set_xlabel("Item / Cut Count")
    ax_fun.set_title(f"Pipeline Filtering Funnel (Source: {diag.get('detection_source', 'yolo_world')})")
    for y_v, val in zip(y_idx, vals):
        ax_fun.text(val + 0.15, y_v, str(val), va="center", fontweight="bold", fontsize=9.5)
    ax_fun.grid(axis="x", alpha=0.25)

    # Panel 2: Stage Timing Waterfall
    ax_time = fig.add_subplot(top_gs[0, 1])
    det_ms = float(result.get("detection_ms", 0.0))
    cls_ms = float(result.get("classification_ms", 0.0))
    post_ms = float(result.get("postprocess_ms", 0.0))
    tot_ms = max(1.0, float(result.get("total_ms", det_ms + cls_ms + post_ms)))
    t_labels = [
        "Stage 1: Detect + M1/M2/M5/M3",
        f"Stage 2: Dual-View CNN ({result['threads_used']} threads)",
        "Stage 3: Fusion + M4 + M6 + Draw",
        "Total Wall Time",
    ]
    t_vals = [det_ms, cls_ms, post_ms, tot_ms]
    t_starts = [0.0, det_ms, det_ms + cls_ms, 0.0]
    t_cols = ["#0284c7", "#16a34a", "#d97706", "#1e293b"]
    ty = np.arange(len(t_labels))[::-1]
    ax_time.barh(ty, t_vals, left=t_starts, color=t_cols, height=0.55)
    ax_time.set_yticks(ty)
    ax_time.set_yticklabels(t_labels, fontsize=8.5)
    ax_time.set_xlim(0, tot_ms * 1.28)
    ax_time.set_xlabel("Milliseconds (ms)")
    ax_time.set_title("Execution Time Waterfall Breakdown")
    for y_v, s_v, val in zip(ty, t_starts, t_vals):
        pct = (val / tot_ms) * 100.0
        ax_time.text(s_v + val + tot_ms * 0.015, y_v, f"{val:.1f} ms ({pct:.0f}%)", va="center", fontsize=8.5, fontweight="bold")
    ax_time.grid(axis="x", alpha=0.25)

    # Bottom Matrix: 6-phase horizontal strip for representative leaves
    bot_gs = outer[1].subgridspec(n_rows, 6, hspace=0.35, wspace=0.14)
    col_headers = [
        "Phase 1: Raw BBox Crop",
        "Phase 2: M5 Retinex Norm",
        "Phase 3: LAB+HSV Mask",
        "Phase 4: GrabCut Mask",
        "Phase 5: Solid-BG Cut (In 1)",
        "Phase 6: Natural-BG Cut (In 2)",
    ]
    for r_i, leaf in enumerate(rep_leaves):
        l_idx = leaf["leaf_index"]
        inter = inter_map.get(l_idx)
        pred = leaf["prediction"]
        dv = leaf.get("dual_view") or {}
        if inter is None:
            nat_arr = _decode_b64_rgb(leaf.get("natural_crop_b64", "")) or _decode_b64_rgb(leaf.get("crop_b64", ""))
            sol_arr = _decode_b64_rgb(leaf.get("crop_b64", "")) or nat_arr
            blank = np.zeros((64, 64), dtype=np.uint8)
            imgs = [nat_arr, nat_arr, blank, blank, sol_arr, nat_arr]
            cmaps = [None, None, "gray", "gray", None, None]
            fg_pct = 100.0
        else:
            imgs = [
                inter["original_rgb"],
                inter["retinex_rgb"],
                inter["initial_mask"],
                inter["grabcut_mask"],
                inter["solid_rgb"],
                inter["natural_rgb"],
            ]
            cmaps = [None, None, "gray", "gray", None, None]
            fg_pct = float(inter.get("mask_fg_ratio", 0.0)) * 100.0

        for c_i in range(6):
            ax = fig.add_subplot(bot_gs[r_i, c_i])
            if imgs[c_i] is not None:
                ax.imshow(imgs[c_i], cmap=cmaps[c_i])
            if r_i == 0:
                ax.set_title(col_headers[c_i], fontsize=9.0, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(
                    f"Leaf #{l_idx}\nanom={leaf.get('anomaly_score', 0):.2f}\ndet={leaf['det_confidence']:.0%}",
                    fontsize=8.2,
                    fontweight="bold",
                )
            if c_i == 3:
                ax.set_xlabel(f"FG kept: {fg_pct:.1f}%", fontsize=7.5)
            elif c_i == 4:
                ax.set_xlabel(f"{_short_disease(dv.get('solid_label', ''))} ({dv.get('solid_confidence', 0):.0%})", fontsize=7.5)
            elif c_i == 5:
                nat_lbl = _short_disease(dv.get("natural_label") or pred.get("label", ""))
                ax.set_xlabel(f"{nat_lbl} ({dv.get('natural_confidence', 0):.0%}) -> {_short_disease(pred.get('label', ''))}", fontsize=7.2)
            ax.set_xticks([])
            ax.set_yticks([])

    out_path = out_dir / f"{stem}_multileaf_pipeline_journey.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_studies_figure(
    plt,
    result: dict,
    out_dir: Path,
    stem: str,
    image_name: str,
) -> Path:
    """Plot 4: Deep Analytical Studies (Triage Space, Dual-View Delta, M4 Consensus, M6 Prior / Margins)."""
    diag = result.get("diagnostics") or {}
    leaves = result["leaves"]
    triage_cands = diag.get("triage_candidates") or []
    consensus = result.get("consensus") or {}
    env_ctx = result.get("field_context")

    fig = plt.figure(figsize=(17.5, 11), dpi=135)
    fig.suptitle(
        f"PhytoSync Quantitative Studies (Triage, Dual-View Fusion, Consensus & Priors) -- {image_name}",
        fontsize=13,
        fontweight="bold",
    )
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.25)

    # ── Panel A: Anomaly Triage Decision Space ──────────────────────────────
    ax_tri = fig.add_subplot(gs[0, 0])
    if triage_cands:
        sel = [c for c in triage_cands if c["selected"]]
        skp = [c for c in triage_cands if not c["selected"]]
        if sel:
            ax_tri.scatter(
                [c["det_confidence"] * 100 for c in sel],
                [c["anomaly_score"] for c in sel],
                c="#16a34a", s=95, edgecolors="#052e16", linewidth=1.2, label=f"Selected for AI ({len(sel)})", zorder=3,
            )
            for c in sel:
                ax_tri.annotate(f"#{c['rank']}", (c["det_confidence"] * 100 + 1.0, c["anomaly_score"] + 0.015), fontsize=8)
        if skp:
            ax_tri.scatter(
                [c["det_confidence"] * 100 for c in skp],
                [c["anomaly_score"] for c in skp],
                c="#94a3b8", marker="X", s=85, edgecolors="#334155", linewidth=0.9, label=f"Skipped by Triage ({len(skp)})", zorder=2,
            )
        if sel and skp:
            cutoff = min(c["anomaly_score"] for c in sel)
            ax_tri.axhline(cutoff, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Selection Cutoff ({cutoff:.2f})")
    ax_tri.set_title("A. Anomaly Triage Decision Space (All Scanned Candidates)")
    ax_tri.set_xlabel("Detection Confidence (%)")
    ax_tri.set_ylabel("Visual Anomaly Score (0..1)")
    ax_tri.set_ylim(-0.05, 1.08)
    ax_tri.legend(fontsize=8, loc="upper right")
    ax_tri.grid(alpha=0.25)

    # ── Panel B: Dual-View Fusion & Confidence Delta Study ──────────────────
    ax_dv = fig.add_subplot(gs[0, 1])
    y_l = np.arange(len(leaves))
    s_vals = [float((l.get("dual_view") or {}).get("solid_confidence", 0.0)) * 100 for l in leaves]
    n_vals = [float((l.get("dual_view") or {}).get("natural_confidence", 0.0)) * 100 for l in leaves]
    f_vals = [float(l["prediction"].get("confidence", 0.0)) * 100 for l in leaves]
    for idx_y, (sv, nv, fv, leaf) in enumerate(zip(s_vals, n_vals, f_vals, leaves)):
        ax_dv.plot([min(sv, nv, fv), max(sv, nv, fv)], [idx_y, idx_y], color="#cbd5e1", linewidth=2.5, zorder=1)
        rel = (leaf.get("dual_view") or {}).get("relation", "solid_only")
        delta = fv - sv
        ax_dv.text(max(sv, nv, fv) + 1.5, idx_y, f"{rel[:14]} ({delta:+.0f}%)", va="center", fontsize=7.5)
    ax_dv.scatter(s_vals, y_l, color="#16a34a", s=70, label="Solid-BG Cut", zorder=3)
    ax_dv.scatter(n_vals, y_l, color="#0284c7", marker="D", s=60, label="Natural-BG Cut", zorder=3)
    ax_dv.scatter(f_vals, y_l, color="#1e293b", marker="*", s=120, label="Fused Final", zorder=4)
    ax_dv.set_yticks(y_l)
    ax_dv.set_yticklabels([f"Leaf #{l['leaf_index']}" for l in leaves], fontsize=8.5)
    ax_dv.set_xlim(0, 138)
    ax_dv.set_ylim(-1.35, max(0.5, len(leaves) - 0.35))
    ax_dv.set_xlabel("Confidence (%)")
    ax_dv.set_title("B. Dual-View Cut Comparison & Fusion Delta per Leaf")
    ax_dv.legend(fontsize=7.8, loc="lower right", ncol=3)
    ax_dv.grid(axis="x", alpha=0.25)

    # ── Panel C: M4 Crop Consensus Voting Diagram ───────────────────────────
    ax_con = fig.add_subplot(gs[1, 0])
    votes = consensus.get("votes") or {}
    if votes:
        c_names = list(votes.keys())
        c_cnts = [votes[c] for c in c_names]
        tot_v = max(1, int(consensus.get("total_voted", sum(c_cnts))))
        c_pcts = [(v / tot_v) * 100.0 for v in c_cnts]
        cons_crop = consensus.get("consensus_crop")
        bar_cols = ["#16a34a" if c == cons_crop else "#ea580c" for c in c_names]
        bars = ax_con.bar(c_names, c_pcts, color=bar_cols, width=0.5)
        ax_con.axhline(60.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Consensus Threshold (60%)")
        for b, cnt, pct in zip(bars, c_cnts, c_pcts):
            ax_con.text(b.get_x() + b.get_width() / 2, pct + 2.0, f"{cnt}/{tot_v} ({pct:.0f}%)", ha="center", fontweight="bold", fontsize=8.5)
        ax_con.set_ylim(0, 118)
        ax_con.legend(fontsize=8)
    else:
        ax_con.text(0.5, 0.5, "No valid crop predictions for consensus voting", ha="center", va="center")
    status_note = f"Consensus={consensus.get('consensus_crop')}" if consensus.get("consensus_reached") else "Below 60% / <3 leaves"
    ax_con.set_title(f"C. M4 Crop Consensus Voting ({status_note}, Outliers={consensus.get('outliers_count', 0)})")
    ax_con.set_ylabel("Share of Voted Leaves (%)")
    ax_con.grid(axis="y", alpha=0.25)

    # ── Panel D: M6 Environmental Prior Shift OR Top-1 vs Top-2 Margin Study ─
    ax_m6 = fig.add_subplot(gs[1, 1])
    prior_rows = [
        (l["leaf_index"], l["prediction"]["env_prior_details"])
        for l in leaves
        if isinstance(l.get("prediction", {}).get("env_prior_details"), dict)
    ]
    if prior_rows:
        p_y = np.arange(len(prior_rows))
        raw_c = [d["raw_confidence"] * 100 for _, d in prior_rows]
        post_c = [d["post_confidence"] * 100 for _, d in prior_rows]
        for idx_p, (rc, pc, (l_i, d)) in enumerate(zip(raw_c, post_c, prior_rows)):
            col = "#16a34a" if pc >= rc else "#dc2626"
            ax_m6.annotate("", xy=(pc, idx_p), xytext=(rc, idx_p), arrowprops=dict(arrowstyle="->", color=col, lw=2.0))
            mult = next(iter(d.get("multipliers", {}).values()), 1.0)
            ax_m6.text(max(rc, pc) + 1.5, idx_p, f"x{mult:.2f} -> {_short_disease(d['post_label'])}", va="center", fontsize=7.6)
        ax_m6.scatter(raw_c, p_y, color="#64748b", s=70, label="Raw Fused Visual Conf")
        ax_m6.scatter(post_c, p_y, color="#0f766e", s=85, marker="s", label="Post-Prior Conf")
        ax_m6.set_yticks(p_y)
        ax_m6.set_yticklabels([f"Leaf #{l_i}" for l_i, _ in prior_rows], fontsize=8.5)
        ax_m6.set_xlim(0, 148)
        ax_m6.set_ylim(-1.25, max(0.5, len(prior_rows) - 0.35))
        ax_m6.set_xlabel("Confidence (%)")
        ax_m6.set_title(
            f"D. M6 Environmental Bayesian Prior Effect (T={env_ctx.get('temperature_c')}C, H={env_ctx.get('humidity_pct')}%, Rain={env_ctx.get('rain_last_48h')})"
        )
        ax_m6.legend(fontsize=7.8, loc="lower right", ncol=2)
        ax_m6.grid(axis="x", alpha=0.25)
    else:
        # Plot Top-1 vs Top-2 Decision Margin per leaf
        margins = []
        m_labels = []
        for l in leaves:
            p = l["prediction"]
            top1 = float(p.get("confidence", 0.0)) * 100.0
            alts = p.get("alternatives") or []
            top2 = float(alts[0].get("confidence", 0.0)) * 100.0 if alts else 0.0
            margins.append(max(0.0, top1 - top2))
            m_labels.append(f"#{l['leaf_index']} {_short_disease(p.get('label', ''))[:16]}")
        y_m = np.arange(len(margins))
        bar_c = ["#16a34a" if m >= 15.0 else "#ea580c" for m in margins]
        ax_m6.barh(y_m, margins, color=bar_c, height=0.58)
        ax_m6.axvline(15.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Sharp Decision Threshold (15%)")
        ax_m6.set_yticks(y_m)
        ax_m6.set_yticklabels(m_labels, fontsize=8)
        ax_m6.set_xlim(0, 108)
        for idx_m, val_m in enumerate(margins):
            ax_m6.text(val_m + 1.2, idx_m, f"{val_m:.1f}%", va="center", fontsize=8)
        ax_m6.set_xlabel("Top-1 minus Top-2 Margin (%)")
        ax_m6.set_title("D. Decision Sharpness Margin (Use --humidity/--temp/--rain for M6 Prior)")
        ax_m6.legend(fontsize=8, loc="lower right")
        ax_m6.grid(axis="x", alpha=0.25)

    out_path = out_dir / f"{stem}_multileaf_studies.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_severity_and_guards_figure(
    plt,
    result: dict,
    out_dir: Path,
    stem: str,
    image_name: str,
) -> Path:
    """Plot 5: M3 Spatial Severity Heatmaps + M1 Fruit Guard Decision Audit + M5 Retinex Shift Study."""
    diag = result.get("diagnostics") or {}
    leaves = result["leaves"]
    sev_vis = diag.get("leaf_severity_visuals") or {}
    inter_map = diag.get("leaf_intermediates") or {}
    triage_cands = diag.get("triage_candidates") or []
    rejected_cands = diag.get("rejected_candidates") or []
    field_sev = result.get("field_severity") or {}

    fig = plt.figure(figsize=(18.5, 13.5), dpi=135)
    fig.suptitle(
        f"M3 Severity Heatmaps, M1 Geometric Fruit Guard & M5 Retinex Illumination Study -- {image_name}",
        fontsize=13,
        fontweight="bold",
    )
    outer = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.05, 1.0], hspace=0.36)

    # ── SECTION 1: M3 Spatial Severity Heatmaps + Field Severity Bar ────────
    rep_sev = _select_representative_leaves(leaves, limit=5)
    s_cols = len(rep_sev) + 1
    gs_sev = outer[0].subgridspec(1, s_cols, wspace=0.18)
    for idx_s, leaf in enumerate(rep_sev):
        ax = fig.add_subplot(gs_sev[0, idx_s])
        l_i = leaf["leaf_index"]
        sev = leaf.get("severity") or {}
        if l_i in sev_vis:
            ax.imshow(_render_severity_overlay(sev_vis[l_i]))
        else:
            arr = _decode_b64_rgb(leaf.get("crop_b64", ""))
            if arr is not None:
                ax.imshow(arr)
        ax.set_title(
            f"Leaf #{l_i}: {sev.get('severity_pct', 0):.1f}% ({sev.get('severity_grade', 'N/A')})\n"
            f"Chl:{sev.get('chlorosis_pct', 0):.1f}% | Nec:{sev.get('necrosis_pct', 0):.1f}%",
            fontsize=8.3,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    ax_gauge = fig.add_subplot(gs_sev[0, s_cols - 1])
    sev_vals = [float((l.get("severity") or {}).get("severity_pct", 0.0)) for l in leaves]
    sev_names = [f"#{l['leaf_index']}" for l in leaves]
    y_s = np.arange(len(leaves))
    bar_cols = ["#16a34a" if v < 15 else ("#eab308" if v < 45 else "#dc2626") for v in sev_vals]
    ax_gauge.barh(y_s, sev_vals, color=bar_cols, height=0.58)
    ax_gauge.axvspan(0, 15, color="#dcfce7", alpha=0.4)
    ax_gauge.axvspan(15, 45, color="#fef9c3", alpha=0.4)
    ax_gauge.axvspan(45, 100, color="#fee2e2", alpha=0.4)
    ax_gauge.axvline(float(field_sev.get("avg_severity_pct", 0.0)), color="#1e293b", linestyle="--", lw=1.4, label=f"Field Avg {field_sev.get('avg_severity_pct', 0):.1f}%")
    ax_gauge.set_yticks(y_s)
    ax_gauge.set_yticklabels(sev_names, fontsize=8)
    ax_gauge.set_xlim(0, 105)
    ax_gauge.set_xlabel("Lesion Area (%) [Yellow=Chlorosis, Red=Necrosis]")
    ax_gauge.set_title(f"Field Severity: {field_sev.get('field_grade', 'N/A')}", fontsize=9)
    ax_gauge.legend(fontsize=7.5, loc="lower right")

    # ── SECTION 2: M1 Geometric Fruit Guard Decision Space & Rejected Panel ─
    gs_fg = outer[1].subgridspec(1, 2, wspace=0.24)
    ax_m1 = fig.add_subplot(gs_fg[0, 0])
    # Shaded M1 fruit rejection zone: circ > 0.84 OR (circ > 0.55 and vein < 2.5)
    ax_m1.axvspan(0.84, 1.05, color="#fecaca", alpha=0.35, label="Reject Zone: Circ > 0.84")
    ax_m1.fill_between([0.55, 0.84], 0.0, 2.5, color="#fed7aa", alpha=0.35, label="Reject Zone: Circ>0.55 & Vein<2.5")

    acc_pts = [c.get("fruit_metrics") for c in triage_cands if c.get("fruit_metrics") and c["fruit_metrics"].get("vein_density", 0) > 0]
    if acc_pts:
        ax_m1.scatter(
            [p["circularity"] for p in acc_pts],
            [p["vein_density"] for p in acc_pts],
            c="#16a34a", s=75, edgecolors="#052e16", label=f"Accepted Leaves ({len(acc_pts)})", zorder=3,
        )
    rej_pts = [r for r in rejected_cands if r.get("circularity", 0) > 0 or r.get("vein_density", 0) > 0]
    if rej_pts:
        ax_m1.scatter(
            [r["circularity"] for r in rej_pts],
            [r["vein_density"] for r in rej_pts],
            c="#dc2626", marker="X", s=100, label=f"Rejected Fruits ({len(rej_pts)})", zorder=4,
        )
    ax_m1.set_xlim(0.0, 1.05)
    max_vein = max([p["vein_density"] for p in acc_pts] + [r["vein_density"] for r in rej_pts], default=10.0)
    ax_m1.set_yscale("symlog", linthresh=3.0)
    ax_m1.set_ylim(0.0, max(15.0, max_vein * 1.5))
    ax_m1.axhline(2.5, color="#ea580c", linestyle=":", linewidth=1.2, label="Vein Min (2.5)")
    ax_m1.set_xlabel("Circularity Index (4*pi*Area / Perimeter^2)")
    ax_m1.set_ylabel("Gabor Vein Density (symlog scale)")
    ax_m1.set_title(f"M1 Fruit Guard Decision Boundary (Total Rejected={len(rejected_cands)})")
    ax_m1.legend(fontsize=7.5, loc="upper right")
    ax_m1.grid(alpha=0.25)

    # Right side of Section 2: Rejected Candidates Gallery OR Audit Card
    if rejected_cands:
        show_rej = rejected_cands[:4]
        gs_rej = gs_fg[0, 1].subgridspec(1, len(show_rej), wspace=0.28)
        for j, rej in enumerate(show_rej):
            ax_r = fig.add_subplot(gs_rej[0, j])
            if rej.get("crop_rgb") is not None:
                ax_r.imshow(rej["crop_rgb"])
            src_tag = "YOLO Fruit" if "prompt" in str(rej.get("source", "")) else "M1 Guard"
            detail = f"C={rej['circularity']:.2f} V={rej['vein_density']:.1f}" if rej["circularity"] > 0 else rej["label"][:14]
            ax_r.set_title(
                f"#{j+1} {src_tag}\n{detail}",
                fontsize=7.8,
                color="#991b1b",
                fontweight="bold",
                pad=4,
            )
            ax_r.set_xticks([])
            ax_r.set_yticks([])
    else:
        ax_r = fig.add_subplot(gs_fg[0, 1])
        ax_r.axis("off")
        rows_txt = ["M1 GEOMETRIC FRUIT GUARD -- CLEAN PASS AUDIT", "-" * 48, "0 objects flagged as smooth round fruit / non-leaf.", ""]
        for c in triage_cands[:6]:
            fm = c.get("fruit_metrics") or {}
            if fm:
                rows_txt.append(
                    f"Rank #{c['rank']} ({c['det_label'][:14]}): circ={fm.get('circularity', 0):.2f}, "
                    f"vein={fm.get('vein_density', 0):.1f}, tex={fm.get('mean_texture', 0):.1f} -> PASS"
                )
        ax_r.text(
            0.03, 0.92, "\n".join(rows_txt),
            transform=ax_r.transAxes, va="top", family="monospace", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0fdf4", edgecolor="#86efac"),
        )

    # ── SECTION 3: M5 Retinex Illumination Study ────────────────────────────
    gs_m5 = outer[2].subgridspec(1, 3, wspace=0.24)
    sample_leaf = rep_sev[0] if rep_sev else (leaves[0] if leaves else None)
    sample_inter = inter_map.get(sample_leaf["leaf_index"]) if sample_leaf else None
    if sample_inter is not None:
        raw_rgb = sample_inter["original_rgb"]
        ret_rgb = sample_inter["retinex_rgb"]
        bal_rgb = sample_inter["balanced_rgb"]
    elif sample_leaf is not None:
        raw_rgb = _decode_b64_rgb(sample_leaf.get("natural_crop_b64") or sample_leaf.get("crop_b64", ""))
        ret_rgb = raw_rgb
        bal_rgb = raw_rgb
    else:
        raw_rgb = ret_rgb = bal_rgb = np.zeros((64, 64, 3), dtype=np.uint8)

    ax_b4 = fig.add_subplot(gs_m5[0, 0])
    ax_b4.imshow(raw_rgb)
    l_raw = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(float)
    ax_b4.set_title(f"M5 Before Retinex (Leaf #{sample_leaf['leaf_index'] if sample_leaf else 1})\nL* mean={l_raw.mean():.1f}, std={l_raw.std():.1f}", fontsize=9)
    ax_b4.axis("off")

    ax_af = fig.add_subplot(gs_m5[0, 1])
    ax_af.imshow(bal_rgb)
    l_ret = cv2.cvtColor(bal_rgb, cv2.COLOR_RGB2LAB)[:, :, 0].astype(float)
    ax_af.set_title(f"M5 After Multi-Scale Retinex + CLAHE\nL* mean={l_ret.mean():.1f} ({l_ret.mean() - l_raw.mean():+.1f}), std={l_ret.std():.1f}", fontsize=9)
    ax_af.axis("off")

    ax_hist = fig.add_subplot(gs_m5[0, 2])
    h_raw, bins_l = np.histogram(l_raw.ravel(), bins=48, range=(0, 255), density=True)
    h_ret, _ = np.histogram(l_ret.ravel(), bins=48, range=(0, 255), density=True)
    ax_hist.plot(bins_l[:-1], h_raw, color="#64748b", linestyle="--", lw=1.8, label="Before Retinex (L*)")
    ax_hist.plot(bins_l[:-1], h_ret, color="#0f766e", lw=2.0, label="After Retinex + CLAHE (L*)")
    ax_hist.fill_between(bins_l[:-1], h_ret, color="#14b8a6", alpha=0.18)
    ax_hist.set_title("LAB Luminance (L*) Distribution Shift", fontsize=9.5)
    ax_hist.set_xlabel("Lightness L* (0=Shadow .. 255=Glare)")
    ax_hist.set_ylabel("Density")
    ax_hist.legend(fontsize=8)
    ax_hist.grid(alpha=0.25)

    out_path = out_dir / f"{stem}_multileaf_severity_and_guards.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
