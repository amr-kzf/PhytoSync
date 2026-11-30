"""Multi-leaf instance segmentation, edge-guided Watershed + GrabCut isolation, and solid-background framing."""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DEFAULT_LEAF_PROMPTS = ["plant leaf", "leaf", "green leaf", "yellow leaf", "brown dried leaf", "tomato fruit"]
FRUIT_PROMPT_LABELS = {"tomato fruit"}
STUDIO_BG_RGB = (176, 178, 174)  # Neutral PlantVillage-like studio gray


@dataclass(frozen=True)
class DetectedLeaf:
    index: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image pixels
    det_confidence: float
    det_label: str
    crop_bytes: bytes
    anomaly_score: float = 0.0
    anomaly_reasons: tuple[str, ...] = ()


def _foliage_mask_lab_hsv(rgb: np.ndarray) -> np.ndarray:
    """Combine HSV + LAB + texture to isolate green, yellow, and brown/blighted leaves (excluding sky/flat soil)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    # Green & yellow foliage
    green_yellow_hsv = cv2.inRange(hsv, np.array([12, 22, 20]), np.array([98, 255, 255])) > 0

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    lab_green_yellow = ((a_ch < 127) | ((b_ch > 136) & (a_ch < 136))) & (l_ch > 18)
    healthy_or_yellow = green_yellow_hsv & lab_green_yellow

    # Blighted / dried brown leaves: warm hue (5..35), moderate value (35..220), textured (not flat soil/sky)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    local_tex = cv2.boxFilter(grad_mag, -1, (9, 9))
    brown_blighted = (
        (h_ch >= 5) & (h_ch <= 38)
        & (s_ch >= 10) & (s_ch <= 210)
        & (v_ch >= 35) & (v_ch <= 220)
        & (local_tex > 24.0)
    )

    combined = healthy_or_yellow | brown_blighted
    mask_u8 = (combined.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask_u8


def _is_smooth_fruit(rgb_patch: np.ndarray, mask_patch: np.ndarray | None = None) -> bool:
    """Reject smooth, glossy round fruits (e.g. green/red tomatoes) that lack leaf vein texture."""
    if rgb_patch.shape[0] < 24 or rgb_patch.shape[1] < 24:
        return False
    valid = (mask_patch > 0) if mask_patch is not None and np.any(mask_patch > 0) else np.ones(rgb_patch.shape[:2], dtype=bool)
    if np.sum(valid) < 100:
        return False
    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY)
    # Erode mask slightly so outer border edge doesn't count as internal vein texture
    if mask_patch is not None:
        inner = cv2.erode(mask_patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        if np.sum(inner) >= 60:
            valid = inner
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))[valid]
    mean_tex = float(np.mean(lap))
    smooth_ratio = float(np.mean(lap < 8.0))
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    # Glossy highlight (low saturation + high brightness) + smooth interior => fruit
    glossy_ratio = float(np.mean((hsv[:, :, 1][valid] < 65) & (hsv[:, :, 2][valid] > 180)))
    return (mean_tex < 11.0) or (smooth_ratio > 0.55 and glossy_ratio > 0.03)


def _edge_separated_foliage_mask(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use Canny/Sobel edges on lightness + color to carve boundaries between overlapping leaves."""
    base_mask = _foliage_mask_lab_hsv(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, _ = cv2.split(lab)

    # Detect strong boundaries between overlapping leaves
    blur_l = cv2.GaussianBlur(l_ch, (5, 5), 0)
    edges_l = cv2.Canny(blur_l, 45, 130)
    edges_a = cv2.Canny(cv2.GaussianBlur(a_ch, (5, 5), 0), 25, 80)
    edges = cv2.bitwise_or(edges_l, edges_a)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    separated = cv2.bitwise_and(base_mask, cv2.bitwise_not(edges))
    return base_mask, separated


def isolate_leaf_on_solid_bg(
    crop_img: Image.Image,
    leaf_mask: np.ndarray | None = None,
    bg_rgb: tuple[int, int, int] = STUDIO_BG_RGB,
    target_size: int = 256,
    pad_fraction: float = 0.12,
) -> Image.Image:
    """Deeply isolate a single leaf silhouette (using mask + GrabCut) and center it on a solid background."""
    rgb = np.array(crop_img.convert("RGB"))
    h, w = rgb.shape[:2]
    if h < 20 or w < 20:
        return crop_img

    initial_mask = leaf_mask.copy() if leaf_mask is not None else _foliage_mask_lab_hsv(rgb)
    if initial_mask.shape[:2] != (h, w):
        initial_mask = cv2.resize(initial_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    if float(np.mean(initial_mask > 0)) < 0.04:
        return crop_img

    # Always mark a 2px outer border as sure background so GrabCut has clean background seeds
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    sure_fg = cv2.erode(initial_mask, k_erode, iterations=1)
    sure_bg = (cv2.dilate(initial_mask, k_erode, iterations=1) == 0)
    sure_bg[:2, :] = True
    sure_bg[-2:, :] = True
    sure_bg[:, :2] = True
    sure_bg[:, -2:] = True

    gc_mask[initial_mask > 0] = cv2.GC_PR_FGD
    gc_mask[sure_fg > 0] = cv2.GC_FGD
    gc_mask[sure_bg] = cv2.GC_BGD

    if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        except Exception:
            refined = initial_mask
    else:
        refined = initial_mask

    # Keep only the single largest connected leaf component
    num_comp, labels, stats, _ = cv2.connectedComponentsWithStats(refined, connectivity=8)
    if num_comp > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_id = int(np.argmax(areas)) + 1
        if areas[best_id - 1] >= 0.03 * (h * w):
            refined = np.where(labels == best_id, 255, 0).astype(np.uint8)

    if float(np.mean(refined > 0)) < 0.03:
        refined = initial_mask

    # Subtle lighting normalization (CLAHE on L channel)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_norm = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(l_ch)
    rgb_norm = cv2.cvtColor(cv2.merge([l_norm, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    rgb_balanced = cv2.addWeighted(rgb, 0.5, rgb_norm, 0.5, 0)

    ys, xs = np.where(refined > 0)
    if len(xs) == 0:
        return crop_img
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    leaf_patch = rgb_balanced[y1:y2, x1:x2]
    alpha_patch = cv2.GaussianBlur(refined[y1:y2, x1:x2], (3, 3), 0).astype(np.float32) / 255.0
    alpha_3 = alpha_patch[:, :, None]

    ph, pw = leaf_patch.shape[:2]
    inner_max = max(16, int(target_size * (1.0 - 2.0 * pad_fraction)))
    scale = min(inner_max / max(1, pw), inner_max / max(1, ph))
    new_w = max(1, int(round(pw * scale)))
    new_h = max(1, int(round(ph * scale)))

    leaf_resized = cv2.resize(leaf_patch, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    alpha_resized = cv2.resize(alpha_3, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if alpha_resized.ndim == 2:
        alpha_resized = alpha_resized[:, :, None]

    canvas = np.full((target_size, target_size, 3), bg_rgb, dtype=np.uint8)
    ox = (target_size - new_w) // 2
    oy = (target_size - new_h) // 2
    bg_slice = canvas[oy:oy + new_h, ox:ox + new_w].astype(np.float32)
    blended = leaf_resized.astype(np.float32) * alpha_resized + bg_slice * (1.0 - alpha_resized)
    canvas[oy:oy + new_h, ox:ox + new_w] = np.clip(blended, 0, 255).astype(np.uint8)

    return Image.fromarray(canvas)


def _score_leaf_features(rgb_patch: np.ndarray, mask_patch: np.ndarray | None = None) -> dict:
    """Compute fast (<0.5ms) color, lesion, and texture features for anomaly triage."""
    valid = (mask_patch > 0) if mask_patch is not None and np.any(mask_patch > 0) else np.ones(rgb_patch.shape[:2], dtype=bool)
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2LAB)
    h, s, v = hsv[:, :, 0][valid], hsv[:, :, 1][valid], hsv[:, :, 2][valid]
    l_ch, a_ch, b_ch = lab[:, :, 0][valid], lab[:, :, 1][valid], lab[:, :, 2][valid]

    # Yellowing (chlorosis: H 12..34), dark/necrotic spots (V < 70 or low greenness), powdery white (S < 45 & V > 175)
    yellow_ratio = float(np.mean((h >= 12) & (h <= 34) & (s >= 30)))
    necrotic_ratio = float(np.mean((v < 68) | ((a_ch > 128) & (b_ch > 128))))
    powdery_ratio = float(np.mean((s < 45) & (v > 175)))
    symptom_ratio = min(1.0, yellow_ratio + necrotic_ratio + 0.7 * powdery_ratio)

    # Color heterogeneity & spotted texture (Laplacian energy)
    color_std = float((np.std(a_ch) + np.std(b_ch)) / 2.0)
    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY)
    lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)[valid]))

    return {
        "symptom_ratio": symptom_ratio,
        "yellow_ratio": yellow_ratio,
        "necrotic_ratio": necrotic_ratio,
        "powdery_ratio": powdery_ratio,
        "color_std": color_std,
        "lap_var": lap_var,
        "mean_a": float(np.mean(a_ch)),
        "mean_b": float(np.mean(b_ch)),
    }


def _rank_candidates_by_anomaly(
    image: Image.Image,
    candidates: list[tuple[float, tuple[int, int, int, int], str, np.ndarray | None]],
) -> list[tuple[float, tuple[int, int, int, int], str, np.ndarray | None, float, tuple[str, ...]]]:
    """Rank all candidate leaves by visual abnormality & canopy outlier score so only suspicious ones go to AI."""
    if not candidates:
        return []

    rgb_full = np.array(image.convert("RGB"))
    feats_list: list[dict] = []
    for _conf, (x1, y1, x2, y2), _lbl, c_mask in candidates:
        patch = rgb_full[y1:y2, x1:x2]
        feats_list.append(_score_leaf_features(patch, c_mask))

    # Canopy baseline (medians across all detected leaves)
    med_a = float(np.median([f["mean_a"] for f in feats_list]))
    med_b = float(np.median([f["mean_b"] for f in feats_list]))
    med_lap = float(np.median([f["lap_var"] for f in feats_list])) + 1e-5

    ranked = []
    for (conf, bbox, lbl, c_mask), f in zip(candidates, feats_list):
        outlier_dist = min(1.0, (abs(f["mean_a"] - med_a) + abs(f["mean_b"] - med_b)) / 35.0)
        texture_spike = min(1.0, f["lap_var"] / max(300.0, 2.5 * med_lap))
        color_het = min(1.0, f["color_std"] / 22.0)

        anomaly = (
            0.45 * f["symptom_ratio"]
            + 0.25 * outlier_dist
            + 0.15 * color_het
            + 0.15 * texture_spike
        )
        anomaly = round(float(np.clip(anomaly, 0.0, 1.0)), 4)

        reasons: list[str] = []
        if f["yellow_ratio"] >= 0.15:
            reasons.append("chlorosis/yellowing")
        if f["necrotic_ratio"] >= 0.15:
            reasons.append("necrosis/dark_spots")
        if f["powdery_ratio"] >= 0.12:
            reasons.append("pale/powdery_patches")
        if outlier_dist >= 0.35:
            reasons.append("canopy_outlier")
        if color_het >= 0.45 or texture_spike >= 0.65:
            reasons.append("spotted_texture")
        if not reasons:
            reasons.append("baseline_sample")

        ranked.append((conf, bbox, lbl, c_mask, anomaly, tuple(reasons)))

    # Sort primarily by anomaly_score (most abnormal/distinctive first), then detection confidence
    ranked.sort(key=lambda item: (item[4], item[0]), reverse=True)
    return ranked


def _opencv_split_leaves(
    image: Image.Image,
    max_leaves: int = 12,
    min_box_ratio: float = 0.003,
    max_box_ratio: float = 0.35,
) -> list[tuple[float, tuple[int, int, int, int], str, np.ndarray]]:
    """Segment individual leaves using edge-carved foliage masking + local-maxima Watershed."""
    rgb = np.array(image.convert("RGB"))
    img_h, img_w = rgb.shape[:2]
    img_area = max(1, img_w * img_h)

    base_mask, sep_mask = _edge_separated_foliage_mask(rgb)
    if np.mean(base_mask > 0) < 0.05:
        return []

    # Distance transform on edge-carved mask so each leaf has its own distance peak
    dist = cv2.distanceTransform(sep_mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (5, 5), 0)

    # Find local maxima separated by ~min_dim/10 pixels to seed individual leaves
    peak_k = max(15, (min(img_h, img_w) // 10) | 1)
    local_max = (dist_smooth == cv2.dilate(dist_smooth, np.ones((peak_k, peak_k), np.uint8))) & (dist_smooth >= 2.2)
    sure_fg = cv2.dilate(local_max.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    sure_bg = cv2.dilate(base_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), markers)

    candidates: list[tuple[float, tuple[int, int, int, int], str, np.ndarray]] = []
    for label_id in range(2, num_labels + 1):
        comp_mask = (markers == label_id).astype(np.uint8) * 255
        ys, xs = np.where(comp_mask > 0)
        if len(xs) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x2 - x1, y2 - y1
        ratio = (bw * bh) / img_area
        if ratio < min_box_ratio or ratio > max_box_ratio or bw < 28 or bh < 28:
            continue

        # Filter out overly skinny stems (aspect ratio > 4.2)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 4.2:
            continue

        # Score by leaf solidity + foliage density, and reject smooth glossy fruits
        solidity = float(np.mean(comp_mask[y1:y2, x1:x2] > 0))
        if solidity < 0.16:
            continue
        if _is_smooth_fruit(rgb[y1:y2, x1:x2], comp_mask[y1:y2, x1:x2]):
            continue

        # Pad slightly while keeping the exact pixel mask aligned
        px, py = max(4, int(bw * 0.08)), max(4, int(bh * 0.08))
        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
        cx2, cy2 = min(img_w, x2 + px), min(img_h, y2 + py)
        crop_mask = comp_mask[cy1:cy2, cx1:cx2]
        score = round(min(0.96, 0.45 + 0.5 * solidity), 4)
        candidates.append((score, (cx1, cy1, cx2, cy2), "cv_watershed_leaf", crop_mask))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


class YoloWorldLeafDetector:
    """Thread-safe, lazy loader for YOLO-World zero-shot leaf detection + deep GrabCut isolation."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        prompts: list[str] | None = None,
        conf_threshold: float = 0.04,
        iou_threshold: float = 0.45,
        min_box_ratio: float = 0.008,
        max_box_ratio: float = 0.45,
        pad_ratio: float = 0.06,
        isolate_background: bool = True,
    ) -> None:
        default_weights = Path(__file__).resolve().parent.parent.parent / "artifacts" / "yolov8s-worldv2.pt"
        env_weights = os.getenv("PHYTOSYNC_YOLO_WORLD_WEIGHTS")
        self.weights_path = str(weights_path or env_weights or default_weights)
        self.prompts = prompts or list(DEFAULT_LEAF_PROMPTS)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.min_box_ratio = min_box_ratio
        self.max_box_ratio = max_box_ratio
        self.pad_ratio = pad_ratio
        self.isolate_background = isolate_background
        self.last_triage_stats: dict[str, int] = {"total_candidates_scanned": 0, "selected_for_ai": 0, "skipped_by_triage": 0}
        self._model = None
        self._lock = threading.Lock()

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is None:
                from ultralytics import YOLOWorld

                weights_file = Path(self.weights_path)
                weights_file.parent.mkdir(parents=True, exist_ok=True)
                model = YOLOWorld(str(weights_file))
                model.set_classes(self.prompts)
                self._model = model

    def detect_and_crop(self, image_bytes: bytes, max_leaves: int = 12) -> list[DetectedLeaf]:
        """Detect individual leaves, isolate each on a solid studio background, and return JPEG crops."""
        self._load()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_w, img_h = image.size
        img_area = max(1, img_w * img_h)

        with self._lock:
            results = self._model.predict(
                source=image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )

        candidates: list[tuple[float, tuple[int, int, int, int], str, np.ndarray | None]] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0].item())
                cls_idx = int(box.cls[0].item()) if box.cls is not None else 0
                label = self.prompts[cls_idx] if 0 <= cls_idx < len(self.prompts) else "leaf"
                if label in FRUIT_PROMPT_LABELS:
                    continue

                box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                ratio = box_area / img_area
                if ratio < self.min_box_ratio or ratio > self.max_box_ratio:
                    continue

                bw = x2 - x1
                bh = y2 - y1
                px = bw * self.pad_ratio
                py = bh * self.pad_ratio
                cx1 = max(0, int(round(x1 - px)))
                cy1 = max(0, int(round(y1 - py)))
                cx2 = min(img_w, int(round(x2 + px)))
                cy2 = min(img_h, int(round(y2 + py)))
                if cx2 - cx1 < 24 or cy2 - cy1 < 24:
                    continue

                crop_rgb = np.array(image.crop((cx1, cy1, cx2, cy2)))
                if _is_smooth_fruit(crop_rgb):
                    continue

                candidates.append((conf, (cx1, cy1, cx2, cy2), label, None))

        if len(candidates) < 3:
            cv_candidates = _opencv_split_leaves(
                image,
                max_leaves=max_leaves,
                min_box_ratio=0.003,
                max_box_ratio=min(0.35, self.max_box_ratio),
            )
            if cv_candidates:
                candidates = cv_candidates

        ranked = _rank_candidates_by_anomaly(image, candidates)
        total_scanned = len(ranked)
        selected = ranked[:max_leaves]
        self.last_triage_stats = {
            "total_candidates_scanned": total_scanned,
            "selected_for_ai": len(selected),
            "skipped_by_triage": max(0, total_scanned - len(selected)),
        }

        detected: list[DetectedLeaf] = []
        for idx, (conf, bbox, label, leaf_mask, anomaly_score, anomaly_reasons) in enumerate(selected, start=1):
            crop = image.crop(bbox)
            if self.isolate_background:
                crop = isolate_leaf_on_solid_bg(crop, leaf_mask=leaf_mask)
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=92)
            detected.append(
                DetectedLeaf(
                    index=idx,
                    bbox=bbox,
                    det_confidence=round(conf, 4),
                    det_label=label,
                    crop_bytes=buf.getvalue(),
                    anomaly_score=anomaly_score,
                    anomaly_reasons=anomaly_reasons,
                )
            )
        return detected
