"""Multi-leaf instance segmentation, edge-guided Watershed + GrabCut isolation, and solid-background framing."""

from __future__ import annotations

import io
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


DEFAULT_LEAF_PROMPTS = ["plant leaf", "leaf", "green leaf", "yellow leaf", "brown dried leaf", "tomato fruit"]
FRUIT_PROMPT_LABELS = {"tomato fruit"}
STUDIO_BG_RGB = (176, 178, 174)  # Neutral PlantVillage-like studio gray

_CIRCULARITY_FRUIT_THRESHOLD = 0.72
_PERFECT_CIRCULARITY_THRESHOLD = 0.84
_VEIN_DENSITY_MIN = 2.5
_ASPECT_RATIO_MIN = 1.15
_ROUNDNESS_MIN = 0.55
_SQUARE_CIRCULARITY_MIN = 0.72
_SQUARE_VEIN_DENSITY_MAX = 4.5
_ROUND_TEXTURE_MAX = 14.0
_ROUND_VEIN_DENSITY_MAX = 3.5
_MEAN_TEXTURE_MAX = 11.0
_SMOOTH_RATIO_MIN = 0.55
_GLOSSY_RATIO_MIN = 0.03
_LAPLACIAN_SMOOTH_PIXEL_MAX = 8.0
_GLOSSY_SATURATION_MAX = 65
_GLOSSY_VALUE_MIN = 180
_FRUIT_MASK_ERODE_MIN_PIXELS = 60

_MIN_FOLIAGE_IMAGE_RATIO = 0.05
_ZOOMED_COMPONENT_IMAGE_RATIO = 0.08
_ZOOMED_COMPONENT_SHARE_MIN = 0.72
_ZOOMED_MAX_COMPONENTS = 2
_ZOOMED_CANOPY_IMAGE_RATIO = 0.75
_ZOOMED_CANOPY_SOLIDITY_MIN = 0.44
_ZOOMED_MIN_COMPONENT_SIZE = 28
_ZOOMED_PADDING_RATIO = 0.06
_SINGLE_BOX_SPLIT_IMAGE_RATIO = 0.70
_MIN_DISTINCT_SPLIT_CANDIDATES = 3

_CONTAINMENT_RATIO_MIN = 0.85
_CANDIDATE_NMS_IOU_THRESHOLD = 0.50
_MIN_CANDIDATE_IMAGE_RATIO = 0.02
_MIN_CANDIDATE_COUNT = 3
_UNDERSEGMENTED_BOX_IMAGE_RATIO = 0.40
_UNDERSEGMENTED_MIN_PEAKS = 3
_WATERSHED_BLUR_KERNEL = (5, 5)
_WATERSHED_PEAK_MIN_KERNEL = 15
_WATERSHED_PEAK_SCALE_DIVISOR = 10
_WATERSHED_MIN_PEAK_DISTANCE = 2.2
_WATERSHED_MARKER_KERNEL = (5, 5)


@dataclass(frozen=True)
class DetectedLeaf:
    index: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image pixels
    det_confidence: float
    det_label: str
    crop_bytes: bytes
    anomaly_score: float = 0.0
    anomaly_reasons: tuple[str, ...] = ()


DetectionCandidate = tuple[float, tuple[int, int, int, int], str, np.ndarray | None]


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


def _analyze_fruit_metrics(
    rgb_patch: np.ndarray,
    mask_patch: np.ndarray | None = None,
) -> dict[str, bool | str | float]:
    """Measure geometry and texture signals used to reject smooth fruits."""
    metrics: dict[str, bool | str | float] = {
        "is_fruit": False,
        "reason": "too_small",
        "circularity": 0.0,
        "vein_density": 0.0,
        "aspect_ratio": 1.0,
        "mean_texture": 0.0,
        "smooth_ratio": 0.0,
        "glossy_ratio": 0.0,
    }
    if rgb_patch.shape[0] < 24 or rgb_patch.shape[1] < 24:
        return metrics
    valid = (mask_patch > 0) if mask_patch is not None and np.any(mask_patch > 0) else np.ones(rgb_patch.shape[:2], dtype=bool)
    if np.sum(valid) < 100:
        return metrics

    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY)
    mask_u8 = (valid.astype(np.uint8) * 255)
    if mask_patch is not None:
        inner = cv2.erode(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        if np.sum(inner) >= _FRUIT_MASK_ERODE_MIN_PIXELS:
            valid = inner
            mask_u8 = (inner.astype(np.uint8) * 255)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 0.0
    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter > 0:
            circularity = float((4.0 * np.pi * area) / (perimeter ** 2))

    vein_response_total = 0.0
    for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        gabor_kernel = cv2.getGaborKernel((21, 21), 4.0, theta, 10.0, 0.5, 0, ktype=cv2.CV_32F)
        response = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, gabor_kernel)
        vein_response_total += float(np.mean(np.abs(response)[valid]))
    vein_density = vein_response_total / 4.0

    height, width = rgb_patch.shape[:2]
    aspect = max(width, height) / (min(width, height) + 1e-6)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))[valid]
    mean_tex = float(np.mean(lap))
    smooth_ratio = float(np.mean(lap < _LAPLACIAN_SMOOTH_PIXEL_MAX))
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    glossy_ratio = float(
        np.mean(
            (hsv[:, :, 1][valid] < _GLOSSY_SATURATION_MAX)
            & (hsv[:, :, 2][valid] > _GLOSSY_VALUE_MIN)
        )
    )

    is_fruit = False
    reason = "accepted_leaf"
    if circularity > _PERFECT_CIRCULARITY_THRESHOLD:
        is_fruit = True
        reason = "circularity"
    elif vein_density < _VEIN_DENSITY_MIN and circularity > _ROUNDNESS_MIN:
        is_fruit = True
        reason = "low_vein_round"
    elif aspect < _ASPECT_RATIO_MIN and circularity > _SQUARE_CIRCULARITY_MIN and vein_density < _SQUARE_VEIN_DENSITY_MAX:
        is_fruit = True
        reason = "square_round"
    elif circularity > _CIRCULARITY_FRUIT_THRESHOLD and (
        mean_tex < _ROUND_TEXTURE_MAX or vein_density < _ROUND_VEIN_DENSITY_MAX
    ):
        is_fruit = True
        reason = "round_smooth"
    elif mean_tex < _MEAN_TEXTURE_MAX or (
        smooth_ratio > _SMOOTH_RATIO_MIN and glossy_ratio > _GLOSSY_RATIO_MIN
    ):
        is_fruit = True
        reason = "smooth_glossy"

    return {
        "is_fruit": is_fruit,
        "reason": reason,
        "circularity": round(circularity, 3),
        "vein_density": round(vein_density, 3),
        "aspect_ratio": round(aspect, 3),
        "mean_texture": round(mean_tex, 2),
        "smooth_ratio": round(smooth_ratio, 3),
        "glossy_ratio": round(glossy_ratio, 3),
    }


def _is_smooth_fruit(rgb_patch: np.ndarray, mask_patch: np.ndarray | None = None) -> bool:
    """Reject round, smooth fruits using geometry and texture signals."""
    return bool(_analyze_fruit_metrics(rgb_patch, mask_patch)["is_fruit"])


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
            logger.exception("GrabCut failed while isolating a detected leaf; using the initial mask")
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
    max_box_ratio: float = 0.95,
) -> list[tuple[float, tuple[int, int, int, int], str, np.ndarray]]:
    """Split foliage with watershed while preserving zoomed-in one- or two-leaf shots."""
    rgb = np.array(image.convert("RGB"))
    img_h, img_w = rgb.shape[:2]
    img_area = max(1, img_w * img_h)

    base_mask, sep_mask = _edge_separated_foliage_mask(rgb)
    fg_pixels = int(np.sum(base_mask > 0))
    if fg_pixels / img_area < _MIN_FOLIAGE_IMAGE_RATIO:
        return []

    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(base_mask, connectivity=8)
    if n_cc > 1:
        component_areas = sorted(
            ((int(cc_stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_cc)),
            reverse=True,
        )
        major_components = [
            (area, idx)
            for area, idx in component_areas
            if area / img_area >= _ZOOMED_COMPONENT_IMAGE_RATIO
        ]
        if 1 <= len(major_components) <= _ZOOMED_MAX_COMPONENTS:
            major_sum = sum(area for area, _ in major_components)
            if major_sum / max(1, fg_pixels) >= _ZOOMED_COMPONENT_SHARE_MIN:
                zoomed_candidates: list[tuple[float, tuple[int, int, int, int], str, np.ndarray]] = []
                for area, idx in major_components:
                    x1 = int(cc_stats[idx, cv2.CC_STAT_LEFT])
                    y1 = int(cc_stats[idx, cv2.CC_STAT_TOP])
                    bw = int(cc_stats[idx, cv2.CC_STAT_WIDTH])
                    bh = int(cc_stats[idx, cv2.CC_STAT_HEIGHT])
                    x2, y2 = x1 + bw, y1 + bh
                    ratio = (bw * bh) / img_area
                    if (
                        ratio < min_box_ratio
                        or ratio > max_box_ratio
                        or bw < _ZOOMED_MIN_COMPONENT_SIZE
                        or bh < _ZOOMED_MIN_COMPONENT_SIZE
                    ):
                        continue

                    comp_mask = (cc_labels == idx).astype(np.uint8) * 255
                    patch_rgb = rgb[y1:y2, x1:x2]
                    patch_mask = comp_mask[y1:y2, x1:x2]
                    solidity = float(np.mean(patch_mask > 0))
                    if ratio > _ZOOMED_CANOPY_IMAGE_RATIO and solidity < _ZOOMED_CANOPY_SOLIDITY_MIN:
                        continue
                    fruit_metrics = _analyze_fruit_metrics(patch_rgb, patch_mask)
                    if fruit_metrics["is_fruit"]:
                        continue

                    px = max(4, int(bw * _ZOOMED_PADDING_RATIO))
                    py = max(4, int(bh * _ZOOMED_PADDING_RATIO))
                    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
                    cx2, cy2 = min(img_w, x2 + px), min(img_h, y2 + py)
                    crop_mask = comp_mask[cy1:cy2, cx1:cx2]
                    score = round(min(0.96, 0.55 + 0.4 * solidity), 4)
                    zoomed_candidates.append((score, (cx1, cy1, cx2, cy2), "cv_zoomed_leaf", crop_mask))
                if zoomed_candidates:
                    return zoomed_candidates

    # Distance transform on edge-carved mask so each leaf has its own distance peak
    dist = cv2.distanceTransform(sep_mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, _WATERSHED_BLUR_KERNEL, 0)

    # Find local maxima separated by ~min_dim/10 pixels to seed individual leaves
    peak_k = max(_WATERSHED_PEAK_MIN_KERNEL, (min(img_h, img_w) // _WATERSHED_PEAK_SCALE_DIVISOR) | 1)
    local_max = (dist_smooth == cv2.dilate(dist_smooth, np.ones((peak_k, peak_k), np.uint8))) & (
        dist_smooth >= _WATERSHED_MIN_PEAK_DISTANCE
    )
    sure_fg = cv2.dilate(
        local_max.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, _WATERSHED_MARKER_KERNEL),
    )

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


def _count_distinct_foliage_peaks(image: Image.Image) -> int:
    """Count separated watershed seeds inside an image region."""
    rgb = np.array(image.convert("RGB"))
    img_h, img_w = rgb.shape[:2]
    _base_mask, sep_mask = _edge_separated_foliage_mask(rgb)
    dist = cv2.distanceTransform(sep_mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, _WATERSHED_BLUR_KERNEL, 0)
    peak_k = max(_WATERSHED_PEAK_MIN_KERNEL, (min(img_h, img_w) // _WATERSHED_PEAK_SCALE_DIVISOR) | 1)
    local_max = (dist_smooth == cv2.dilate(dist_smooth, np.ones((peak_k, peak_k), np.uint8))) & (
        dist_smooth >= _WATERSHED_MIN_PEAK_DISTANCE
    )
    sure_fg = cv2.dilate(
        local_max.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, _WATERSHED_MARKER_KERNEL),
    )
    labels, _ = cv2.connectedComponents(sure_fg)
    return max(0, labels - 1)


def _candidate_box_area(candidate: DetectionCandidate) -> int:
    x1, y1, x2, y2 = candidate[1]
    return max(0, x2 - x1) * max(0, y2 - y1)


def _remove_contained_candidates(candidates: list[DetectionCandidate]) -> list[DetectionCandidate]:
    """Remove boxes that are mostly contained within a larger candidate."""
    kept = []
    for index, candidate in enumerate(candidates):
        x1, y1, x2, y2 = candidate[1]
        area = _candidate_box_area(candidate)
        if area <= 0:
            continue
        contained = False
        for other_index, other in enumerate(candidates):
            if other_index == index or _candidate_box_area(other) <= area:
                continue
            ox1, oy1, ox2, oy2 = other[1]
            iw = max(0, min(x2, ox2) - max(x1, ox1))
            ih = max(0, min(y2, oy2) - max(y1, oy1))
            if (iw * ih) / area >= _CONTAINMENT_RATIO_MIN:
                contained = True
                break
        if not contained:
            kept.append(candidate)
    return kept


def _suppress_overlapping_candidates(candidates: list[DetectionCandidate]) -> list[DetectionCandidate]:
    """Apply score-ordered non-maximum suppression to candidate boxes."""
    selected: list[DetectionCandidate] = []
    for candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        x1, y1, x2, y2 = candidate[1]
        area = _candidate_box_area(candidate)
        suppress = False
        for other in selected:
            ox1, oy1, ox2, oy2 = other[1]
            iw = max(0, min(x2, ox2) - max(x1, ox1))
            ih = max(0, min(y2, oy2) - max(y1, oy1))
            intersection = iw * ih
            union = area + _candidate_box_area(other) - intersection
            if union > 0 and intersection / union > _CANDIDATE_NMS_IOU_THRESHOLD:
                suppress = True
                break
        if not suppress:
            selected.append(candidate)
    return selected


def _clip_candidates_to_disjoint_boxes(candidates: list[DetectionCandidate]) -> list[DetectionCandidate]:
    """Trim lower-scored boxes against accepted boxes so returned rectangles do not overlap."""
    selected: list[DetectionCandidate] = []
    for candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        x1, y1, x2, y2 = candidate[1]
        original_box = (x1, y1, x2, y2)
        for other in selected:
            ox1, oy1, ox2, oy2 = other[1]
            iw = max(0, min(x2, ox2) - max(x1, ox1))
            ih = max(0, min(y2, oy2) - max(y1, oy1))
            if not iw or not ih:
                continue
            options = (
                (x1, y1, min(x2, ox1), y2),
                (max(x1, ox2), y1, x2, y2),
                (x1, y1, x2, min(y2, oy1)),
                (x1, max(y1, oy2), x2, y2),
            )
            x1, y1, x2, y2 = max(
                options,
                key=lambda box: max(0, box[2] - box[0]) * max(0, box[3] - box[1]),
            )
            if x1 >= x2 or y1 >= y2:
                break

        if x1 >= x2 or y1 >= y2:
            continue
        mask = candidate[3]
        if mask is not None:
            ox1, oy1, _, _ = original_box
            mask = mask[y1 - oy1:y2 - oy1, x1 - ox1:x2 - ox1]
        selected.append((candidate[0], (x1, y1, x2, y2), candidate[2], mask))
    return selected


def _filter_small_candidates(
    candidates: list[DetectionCandidate],
    img_area: int,
) -> list[DetectionCandidate]:
    """Drop small boxes unless that would leave fewer than three candidates."""
    large_enough = [
        candidate
        for candidate in candidates
        if _candidate_box_area(candidate) / max(1, img_area) >= _MIN_CANDIDATE_IMAGE_RATIO
    ]
    if len(large_enough) >= _MIN_CANDIDATE_COUNT:
        return large_enough
    if len(candidates) >= _MIN_CANDIDATE_COUNT:
        return sorted(candidates, key=_candidate_box_area, reverse=True)[:_MIN_CANDIDATE_COUNT]
    return large_enough or sorted(candidates, key=_candidate_box_area, reverse=True)[:1]


def _split_undersegmented_candidate(
    image: Image.Image,
    candidates: list[DetectionCandidate],
    max_leaves: int,
    max_box_ratio: float,
) -> list[DetectionCandidate]:
    """Split a large single blob only when its foliage mask has several distinct peaks."""
    if len(candidates) != 1:
        return candidates
    candidate = candidates[0]
    if _candidate_box_area(candidate) / max(1, image.width * image.height) <= _UNDERSEGMENTED_BOX_IMAGE_RATIO:
        return candidates

    x1, y1, x2, y2 = candidate[1]
    region = image.crop((x1, y1, x2, y2))
    if _count_distinct_foliage_peaks(region) < _UNDERSEGMENTED_MIN_PEAKS:
        return candidates

    split_candidates = _opencv_split_leaves(
        image,
        max_leaves=max_leaves,
        min_box_ratio=0.003,
        max_box_ratio=max_box_ratio,
    )
    if len(split_candidates) >= _MIN_DISTINCT_SPLIT_CANDIDATES:
        return split_candidates
    return candidates


def _ensure_candidate_fallback(
    candidates: list[DetectionCandidate],
    img_w: int,
    img_h: int,
) -> list[DetectionCandidate]:
    """Keep the original image available to the classifier if detection found nothing."""
    if candidates:
        return candidates
    return [(0.0, (0, 0, img_w, img_h), "full_image_fallback", None)]


class YoloWorldLeafDetector:
    """Thread-safe, lazy loader for YOLO-World zero-shot leaf detection + deep GrabCut isolation."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        prompts: list[str] | None = None,
        conf_threshold: float = 0.04,
        iou_threshold: float = 0.45,
        min_box_ratio: float = 0.008,
        max_box_ratio: float = 0.95,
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

        candidates: list[DetectionCandidate] = []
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

        if len(candidates) == 0:
            cv_candidates = _opencv_split_leaves(
                image,
                max_leaves=max_leaves,
                min_box_ratio=0.003,
                max_box_ratio=self.max_box_ratio,
            )
            if cv_candidates:
                candidates = cv_candidates
        elif len(candidates) == 1:
            _, (bx1, by1, bx2, by2), _, _ = candidates[0]
            single_ratio = ((bx2 - bx1) * (by2 - by1)) / img_area
            if single_ratio > _SINGLE_BOX_SPLIT_IMAGE_RATIO:
                cv_candidates = _opencv_split_leaves(
                    image,
                    max_leaves=max_leaves,
                    min_box_ratio=0.003,
                    max_box_ratio=self.max_box_ratio,
                )
                if len(cv_candidates) >= _MIN_DISTINCT_SPLIT_CANDIDATES:
                    candidates = cv_candidates

        candidates = _split_undersegmented_candidate(
            image,
            candidates,
            max_leaves=max_leaves,
            max_box_ratio=self.max_box_ratio,
        )
        candidates = _remove_contained_candidates(candidates)
        candidates = _suppress_overlapping_candidates(candidates)
        candidates = _clip_candidates_to_disjoint_boxes(candidates)
        candidates = _filter_small_candidates(candidates, img_area)
        candidates = _ensure_candidate_fallback(candidates, img_w, img_h)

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
