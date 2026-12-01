"""Multi-leaf instance segmentation, edge-guided Watershed + GrabCut isolation, and solid-background framing.

Improvements (v2):
  M1 — Geometric Fruit Guard: Circularity Index + Gabor Vein Density + Aspect Ratio to reject round fruits.
  M2 — Dead/Crispy Foliage: Expanded YOLO prompts & dead-foliage color validator so necrotic dry leaves
       are accepted (not mistaken for soil/background) even when heavily browned.
  M5 — Retinex field normalization applied before GrabCut so harsh sunlight / shadows do not fool the CNN.
"""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# M2: Expanded prompts so YOLO-World also hunts for dead/crispy/necrotic foliage
# ---------------------------------------------------------------------------
DEFAULT_LEAF_PROMPTS = [
    "plant leaf",
    "green leaf",
    "yellow leaf",
    "crop leaf blade",           # Wheat, maize, rice & cereal foliage
    "dry dead plant leaf",        # M2: necrotic / desiccated leaves
    "brown curled diseased leaf", # M2: late-blight / fire-blight curled leaves
    "wilted necrotic foliage",    # M2: heavily wilted canopy
    "yellow chlorotic leaf",      # M2: chlorosis / nutrient deficiency
    "tomato fruit",               # kept so FRUIT_PROMPT_LABELS can still reject it
]
FRUIT_PROMPT_LABELS = {"tomato fruit"}
STUDIO_BG_RGB = (176, 178, 174)  # Neutral PlantVillage-like studio gray

# M1 thresholds — empirically calibrated with zero-mean L1-normalized Gabor kernels
_CIRCULARITY_FRUIT_THRESHOLD = 0.72   # above this + smooth/glossy → round fruit
_VEIN_DENSITY_MIN = 0.80              # calibrated normalized Gabor below this → veinless surface
_ASPECT_RATIO_MIN = 1.25              # near-square blobs combined with circularity/gloss


@dataclass(frozen=True)
class DetectedLeaf:
    index: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image pixels
    det_confidence: float
    det_label: str
    crop_bytes: bytes
    anomaly_score: float = 0.0
    anomaly_reasons: tuple[str, ...] = ()
    # M3 — Severity index computed at isolation time
    severity: dict | None = None
    # Dual-view: original crop with natural field background
    natural_crop_bytes: bytes = b""


def _fill_mask_holes(mask_u8: np.ndarray, close_ksize: int = 7) -> np.ndarray:
    """Close small cracks and fill all interior holes so leaf lesions never leak to background."""
    if not np.any(mask_u8 > 0):
        return mask_u8
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k, iterations=1)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return closed
    filled = np.zeros_like(closed)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _foliage_mask_lab_hsv(rgb: np.ndarray) -> np.ndarray:
    """Combine HSV + LAB + texture to isolate green, yellow, and brown/blighted leaves (excluding sky/flat soil)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    # Green & yellow foliage
    green_yellow_hsv = cv2.inRange(hsv, np.array([12, 22, 20]), np.array([98, 255, 255])) > 0

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    lab_green_yellow = ((a_ch < 127) | ((b_ch > 136) & (a_ch < 138))) & (l_ch > 18)
    healthy_or_yellow = green_yellow_hsv & lab_green_yellow

    # Blighted / dried brown leaves: warm hue (7..35), moderate saturation & texture (avoid flat dirt)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    local_tex = cv2.boxFilter(grad_mag, -1, (9, 9))
    brown_blighted = (
        (h_ch >= 7) & (h_ch <= 35)
        & (s_ch >= 18) & (s_ch <= 200)
        & (v_ch >= 38) & (v_ch <= 215)
        & (local_tex > 26.0)
    )

    combined = healthy_or_yellow | brown_blighted
    mask_u8 = (combined.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask_u8


def _is_soil_or_non_leaf_clutter(rgb_patch: np.ndarray, mask_patch: np.ndarray | None = None) -> tuple[bool, str]:
    """Reject bare soil/mulch clumps and rigid wooden stakes before classification."""
    if rgb_patch.shape[0] < 16 or rgb_patch.shape[1] < 16:
        return True, "tiny_clutter"

    valid = (
        (mask_patch > 0)
        if mask_patch is not None and np.any(mask_patch > 0)
        else np.ones(rgb_patch.shape[:2], dtype=bool)
    )
    if np.sum(valid) < 80:
        return True, "sparse_clutter"

    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2LAB)
    h_vals = hsv[:, :, 0][valid]
    s_vals = hsv[:, :, 1][valid]
    v_vals = hsv[:, :, 2][valid]
    l_vals = lab[:, :, 0][valid]
    a_vals = lab[:, :, 1][valid]
    b_vals = lab[:, :, 2][valid]

    chlorophyll_ratio = float(np.mean((h_vals >= 22) & (h_vals <= 96) & (s_vals >= 24) & (v_vals >= 25) & (a_vals < 127)))
    yellow_chlorosis_ratio = float(np.mean((h_vals >= 16) & (h_vals <= 35) & (s_vals >= 40) & (b_vals > 143) & (a_vals <= 132) & (l_vals > 55)))
    plant_chroma_ratio = chlorophyll_ratio + yellow_chlorosis_ratio

    # Bare soil / clay / dull brown mud: negligible green/yellow chroma + uniform chromatic spread
    color_spread = float(np.std(a_vals) + np.std(b_vals))
    gray_p = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY)
    lap_med = float(np.median(np.abs(cv2.Laplacian(gray_p, cv2.CV_32F))[valid]))
    if plant_chroma_ratio < 0.05 and float(np.mean(s_vals)) < 98.0 and color_spread < 12.0 and lap_med < 20.0:
        return True, f"bare_soil(chroma={plant_chroma_ratio:.2f},spread={color_spread:.1f})"

    # Uniform out-of-focus background bokeh (very flat color AND nearly zero Laplacian detail)
    if lap_med < 2.0 and color_spread < 7.5:
        return True, f"uniform_blur_bg(lap_med={lap_med:.1f},spread={color_spread:.1f})"

    # Dark soil shadows or dead bamboo stakes: overly elongated + nearly devoid of plant chroma
    h_p, w_p = rgb_patch.shape[:2]
    aspect = max(h_p, w_p) / max(1, min(h_p, w_p))
    if aspect > 3.1 and plant_chroma_ratio < 0.08:
        return True, f"wood_stake_or_twig(aspect={aspect:.2f})"

    return False, "valid_foliage"


def _analyze_fruit_metrics(rgb_patch: np.ndarray, mask_patch: np.ndarray | None = None) -> dict:
    """
    M1 — Geometric Fruit Guard metrics & decision.

    Computes circularity, zero-mean L1-normalized Gabor vein density, aspect ratio,
    red fruit color ratio, and interior Laplacian/gloss texture.
    """
    base_metrics = {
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
        return base_metrics

    valid = (
        (mask_patch > 0)
        if mask_patch is not None and np.any(mask_patch > 0)
        else np.ones(rgb_patch.shape[:2], dtype=bool)
    )
    if np.sum(valid) < 100:
        return base_metrics

    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY)

    # Erode mask so outer edge-pixels don't inflate vein scores
    mask_u8 = (valid.astype(np.uint8) * 255)
    if mask_patch is not None:
        inner = cv2.erode(mask_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        if np.sum(inner) >= 60:
            valid = inner
            mask_u8 = (inner.astype(np.uint8) * 255)

    # Signal 1: Circularity (4π·Area / Perimeter²)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 0.0
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter > 0:
            circularity = float((4.0 * np.pi * area) / (perimeter ** 2))

    # Signal 2: Zero-mean L1-normalized Gabor Vein Density (calibrated ~0..15)
    vein_response_total = 0.0
    gray_f = gray.astype(np.float32)
    for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        gabor_k = cv2.getGaborKernel((15, 15), 3.0, theta, 8.0, 0.5, np.pi / 2, ktype=cv2.CV_32F)
        gabor_k -= float(gabor_k.mean())
        denom = float(np.sum(np.abs(gabor_k))) + 1e-6
        gabor_k /= denom
        resp = cv2.filter2D(gray_f, cv2.CV_32F, gabor_k)
        vein_response_total += float(np.mean(np.abs(resp)[valid]))
    vein_density = vein_response_total / 4.0

    # Signal 3: Aspect Ratio Guard
    h_patch, w_patch = rgb_patch.shape[:2]
    aspect = max(w_patch, h_patch) / (min(w_patch, h_patch) + 1e-6)

    # Signal 4: Interior Laplacian texture + HSV glossiness + Ripe red/orange fruit color
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))[valid]
    mean_tex = float(np.mean(lap))
    median_tex = float(np.median(lap))
    smooth_ratio = float(np.mean(lap < 8.0))
    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    h_v, s_v, v_v = hsv[:, :, 0][valid], hsv[:, :, 1][valid], hsv[:, :, 2][valid]
    glossy_ratio = float(np.mean((s_v < 70) & (v_v > 180)))
    red_fruit_ratio = float(np.mean(((h_v <= 9) | (h_v >= 165)) & (s_v >= 65) & (v_v >= 45)))

    is_fruit = False
    reason = "accepted_leaf"
    if circularity > 0.84:
        is_fruit = True
        reason = f"circularity>0.84 ({circularity:.2f})"
    elif red_fruit_ratio > 0.30 and circularity > 0.52 and aspect < 1.65:
        is_fruit = True
        reason = f"red_fruit(red={red_fruit_ratio:.2f},circ={circularity:.2f})"
    elif vein_density < _VEIN_DENSITY_MIN and circularity > 0.58 and aspect < 1.65:
        is_fruit = True
        reason = f"low_vein({vein_density:.2f})+round({circularity:.2f})"
    elif aspect < 1.38 and circularity > 0.60 and glossy_ratio > 0.03 and median_tex < 14.0:
        is_fruit = True
        reason = f"glossy_round_fruit(circ={circularity:.2f},gloss={glossy_ratio:.2f},med={median_tex:.1f})"
    elif circularity > _CIRCULARITY_FRUIT_THRESHOLD and (mean_tex < 14.0 or vein_density < 0.75):
        is_fruit = True
        reason = f"round_smooth(circ={circularity:.2f},tex={mean_tex:.1f})"
    elif circularity > 0.58 and aspect < 1.65 and ((mean_tex < 11.0) or (smooth_ratio > 0.55 and glossy_ratio > 0.03)):
        is_fruit = True
        reason = f"smooth_glossy(circ={circularity:.2f},tex={mean_tex:.1f},gloss={glossy_ratio:.2f})"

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
    """
    M1 — Geometric Fruit Guard.

    Rejects smooth/glossy round objects (tomatoes, peppers, etc.) using circularity,
    Gabor vein density, aspect ratio, and Laplacian/gloss texture signals.
    """
    return bool(_analyze_fruit_metrics(rgb_patch, mask_patch)["is_fruit"])


def _is_dead_foliage_valid(rgb_patch: np.ndarray, mask_patch: np.ndarray | None = None) -> bool:
    """
    M2 — Dead/Crispy Foliage Validator.

    Returns True when the region is a brown/grey/necrotic leaf candidate that is
    worth passing to the classifier (not flat soil, not sky, not a stem stub).

    The validator complements _is_smooth_fruit: fruit-filter runs first to reject
    round smooth blobs; this validator then rescues heavily diseased leaves whose
    color would otherwise be suppressed by the green/yellow-only foliage mask.
    """
    if rgb_patch.shape[0] < 20 or rgb_patch.shape[1] < 20:
        return False

    valid = (
        (mask_patch > 0)
        if mask_patch is not None and np.any(mask_patch > 0)
        else np.ones(rgb_patch.shape[:2], dtype=bool)
    )
    if np.sum(valid) < 80:
        return False

    hsv = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1][valid].astype(float)
    v = hsv[:, :, 2][valid].astype(float)

    # Brown / tan / russet pixels: Sat 10–160, Val 30–185
    brown_ratio = float(np.mean((s >= 10) & (s <= 160) & (v >= 30) & (v <= 185)))

    # Reject flat black (soil shadow) or pure white (overexposure)
    too_dark = float(np.mean(v < 25))
    too_bright = float(np.mean(v > 245))

    # Must have enough textural gradient (not flat soil)
    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tex = float(np.mean(cv2.magnitude(gx, gy)[valid]))

    return (brown_ratio > 0.35) and (too_dark < 0.5) and (too_bright < 0.6) and (tex > 8.0)


# ---------------------------------------------------------------------------
# M5 — Multi-Scale Retinex: normalize harsh field illumination before inference
# ---------------------------------------------------------------------------
def _apply_retinex(rgb: np.ndarray, sigmas: tuple[float, ...] = (15.0, 80.0, 250.0)) -> np.ndarray:
    """
    M5 — Luminance-Only Multi-Scale Retinex (MSR) in LAB space.

    Normalizes harsh sunlight glare and deep canopy shadows on L* ONLY while
    leaving a* and b* chrominance untouched so yellow/brown disease lesions
    never shift toward false pink/magenta tones.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_orig = lab[:, :, 0]
    l_pos = l_orig + 1.0  # avoid log(0)

    retinex = np.zeros_like(l_pos)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(l_pos, (0, 0), sigma)
        retinex += np.log(l_pos) - np.log(blur + 1.0)
    retinex /= len(sigmas)

    lo, hi = float(np.percentile(retinex, 1.0)), float(np.percentile(retinex, 99.0))
    if hi - lo < 1e-6:
        lo, hi = float(retinex.min()), float(retinex.max())
    l_ret = np.clip((retinex - lo) / (hi - lo + 1e-6) * 255.0, 0.0, 255.0)

    lab[:, :, 0] = np.clip(0.55 * l_ret + 0.45 * l_orig, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _edge_separated_foliage_mask(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use strong luminance overlap boundaries to separate leaves without tearing internal disease spots."""
    base_mask = _foliage_mask_lab_hsv(rgb)
    # Seal small interior lesion gaps so Watershed peaks track whole leaves rather than spot rings
    closed_base = _fill_mask_holes(base_mask, close_ksize=5)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0]
    blur_l = cv2.GaussianBlur(l_ch, (7, 7), 0)
    edges_l = cv2.Canny(blur_l, 55, 145)
    edges_l = cv2.dilate(edges_l, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    separated = cv2.bitwise_and(closed_base, cv2.bitwise_not(edges_l))
    return closed_base, separated


def isolate_leaf_on_solid_bg(
    crop_img: Image.Image,
    leaf_mask: np.ndarray | None = None,
    bg_rgb: tuple[int, int, int] = STUDIO_BG_RGB,
    target_size: int = 256,
    pad_fraction: float = 0.06,
    return_intermediates: bool = False,
) -> Image.Image | tuple[Image.Image, dict]:
    """Deeply isolate a single leaf silhouette (hole-filled mask + GrabCut) on a solid studio background.

    M5: Luminance-only Retinex normalizes field lighting before mask extraction.
    Interior holes are filled both pre- and post-GrabCut so yellow/brown disease lesions
    inside the leaf contour are never misclassified as background.
    """
    rgb = np.array(crop_img.convert("RGB"))
    h, w = rgb.shape[:2]
    if h < 20 or w < 20:
        if return_intermediates:
            empty_m = np.full((max(1, h), max(1, w)), 255, dtype=np.uint8)
            return crop_img, {
                "original_rgb": rgb,
                "retinex_rgb": rgb,
                "initial_mask": empty_m,
                "grabcut_mask": empty_m,
                "balanced_rgb": rgb,
                "solid_rgb": rgb,
                "mask_fg_ratio": 1.0,
            }
        return crop_img

    # M5: Normalize field luminance before mask extraction (preserves lesion hue/chroma)
    rgb_ret = _apply_retinex(rgb)

    if leaf_mask is not None:
        initial_mask = leaf_mask.copy()
    else:
        initial_mask = cv2.bitwise_or(_foliage_mask_lab_hsv(rgb), _foliage_mask_lab_hsv(rgb_ret))

    if initial_mask.shape[:2] != (h, w):
        initial_mask = cv2.resize(initial_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Seal interior disease lesions & chlorotic patches so GrabCut preserves them as leaf tissue
    initial_mask = _fill_mask_holes(initial_mask, close_ksize=7)

    if float(np.mean(initial_mask > 0)) < 0.04:
        if return_intermediates:
            return crop_img, {
                "original_rgb": rgb,
                "retinex_rgb": rgb_ret,
                "initial_mask": initial_mask,
                "grabcut_mask": initial_mask,
                "balanced_rgb": rgb_ret,
                "solid_rgb": rgb,
                "mask_fg_ratio": float(np.mean(initial_mask > 0)),
            }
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

    # Keep only the single largest connected leaf component and seal any interior lesion holes
    num_comp, labels, stats, _ = cv2.connectedComponentsWithStats(refined, connectivity=8)
    if num_comp > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_id = int(np.argmax(areas)) + 1
        if areas[best_id - 1] >= 0.03 * (h * w):
            refined = np.where(labels == best_id, 255, 0).astype(np.uint8)
    refined = _fill_mask_holes(refined, close_ksize=5)

    if float(np.mean(refined > 0)) < 0.03:
        refined = initial_mask

    # Subtle lighting normalization (CLAHE on L channel) blended with Retinex result
    lab = cv2.cvtColor(rgb_ret, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_norm = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(l_ch)
    rgb_norm = cv2.cvtColor(cv2.merge([l_norm, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    rgb_balanced = cv2.addWeighted(rgb_ret, 0.5, rgb_norm, 0.5, 0)

    ys, xs = np.where(refined > 0)
    if len(xs) == 0:
        if return_intermediates:
            return crop_img, {
                "original_rgb": rgb,
                "retinex_rgb": rgb_ret,
                "initial_mask": initial_mask,
                "grabcut_mask": refined,
                "balanced_rgb": rgb_balanced,
                "solid_rgb": rgb,
                "mask_fg_ratio": float(np.mean(refined > 0)),
            }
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

    out_img = Image.fromarray(canvas)
    if return_intermediates:
        return out_img, {
            "original_rgb": rgb,
            "retinex_rgb": rgb_ret,
            "initial_mask": initial_mask,
            "grabcut_mask": refined,
            "balanced_rgb": rgb_balanced,
            "solid_rgb": canvas,
            "mask_fg_ratio": round(float(np.mean(refined > 0)), 4),
        }
    return out_img


# ---------------------------------------------------------------------------
# M3 — Disease Severity Area Quantification
# ---------------------------------------------------------------------------
def compute_severity_masks(rgb_leaf: np.ndarray, leaf_mask: np.ndarray | None) -> dict[str, np.ndarray]:
    """Compute LAB phenotype lesion masks (chlorosis, reddish-brown necrosis, dark necrosis)."""
    valid = (leaf_mask > 0) if leaf_mask is not None and np.any(leaf_mask > 0) else np.ones(rgb_leaf.shape[:2], dtype=bool)
    lab = cv2.cvtColor(rgb_leaf, cv2.COLOR_RGB2LAB)
    l_ch = lab[:, :, 0].astype(float)
    a_ch = lab[:, :, 1].astype(float)
    b_ch = lab[:, :, 2].astype(float)

    necrotic_ab = (a_ch > 138) & valid
    dark_necrosis = (l_ch < 55) & valid
    chlorosis = (b_ch > 155) & (a_ch >= 120) & (l_ch >= 60) & (l_ch < 185) & valid
    lesion_mask = (necrotic_ab | dark_necrosis | chlorosis).astype(np.uint8)
    return {
        "valid": valid,
        "necrotic_ab": necrotic_ab,
        "dark_necrosis": dark_necrosis,
        "chlorosis": chlorosis,
        "lesion_mask": lesion_mask,
    }


def compute_severity_index(rgb_leaf: np.ndarray, leaf_mask: np.ndarray) -> dict:
    """
    M3 — Quantify the percentage of diseased/necrotic tissue on a single isolated leaf.

    Uses LAB colour space to identify three lesion phenotypes:
      • Reddish/brown necrosis  (a* channel elevated)
      • Dark / fully necrotic   (L* very low)
      • Chlorotic yellowing     (b* high + L* moderate)
    """
    if rgb_leaf.shape[0] < 16 or rgb_leaf.shape[1] < 16:
        return {"severity_pct": 0.0, "severity_grade": "Unknown", "lesion_px": 0, "total_leaf_px": 0, "action": "Image too small for severity analysis."}

    masks = compute_severity_masks(rgb_leaf, leaf_mask)
    total_px = int(np.sum(masks["valid"]))
    if total_px < 50:
        return {"severity_pct": 0.0, "severity_grade": "Unknown", "lesion_px": 0, "total_leaf_px": total_px, "action": "Leaf area too small."}

    lesion_px = int(np.sum(masks["lesion_mask"]))
    severity_pct = round((lesion_px / total_px) * 100.0, 1)

    if severity_pct < 15.0:
        grade = "Early"
        action = "Monitor closely. Consider preventive copper-based spray or neem oil."
    elif severity_pct < 45.0:
        grade = "Moderate"
        action = "Apply Mancozeb (2.5 g/L) or Metalaxyl within 48 hours. Remove visibly infected leaves."
    else:
        grade = "Severe"
        action = "Immediate Chlorothalonil + systemic fungicide. Remove severely infected plants to halt spread."

    return {
        "severity_pct": severity_pct,
        "severity_grade": grade,
        "lesion_px": lesion_px,
        "total_leaf_px": total_px,
        "chlorosis_pct": round((int(np.sum(masks["chlorosis"])) / total_px) * 100.0, 1),
        "necrosis_pct": round((int(np.sum(masks["necrotic_ab"] | masks["dark_necrosis"])) / total_px) * 100.0, 1),
        "action": action,
    }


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
    """Rank all candidate leaves by visual abnormality & leaf size integrity so real leaves go to AI first."""
    if not candidates:
        return []

    rgb_full = np.array(image.convert("RGB"))
    img_area = max(1, rgb_full.shape[0] * rgb_full.shape[1])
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
        x1, y1, x2, y2 = bbox
        area_ratio = ((x2 - x1) * (y2 - y1)) / img_area
        # Reward well-framed real leaves (~2-25% of frame) and gently penalize tiny edge scraps
        size_score = min(1.0, area_ratio / 0.04)

        outlier_dist = min(1.0, (abs(f["mean_a"] - med_a) + abs(f["mean_b"] - med_b)) / 35.0)
        texture_spike = min(1.0, f["lap_var"] / max(300.0, 2.5 * med_lap))
        color_het = min(1.0, f["color_std"] / 22.0)

        anomaly = (
            0.38 * f["symptom_ratio"]
            + 0.18 * outlier_dist
            + 0.14 * color_het
            + 0.12 * texture_spike
            + 0.18 * size_score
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

    # Sort primarily by anomaly_score (most abnormal/well-sized leaves first), then detection confidence
    ranked.sort(key=lambda item: (item[4], item[0]), reverse=True)
    return ranked


def _box_overlap_ratios(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> tuple[float, float]:
    """Return (IoU, intersection_over_min_box_area) for smart YOLO + OpenCV hybrid merging."""
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    iou = inter / max(1, a1 + a2 - inter)
    io_min = inter / min(a1, a2)
    return float(iou), float(io_min)


def _opencv_split_leaves(
    image: Image.Image,
    max_leaves: int = 12,
    min_box_ratio: float = 0.008,
    max_box_ratio: float = 0.95,
    rejected_out: list[dict] | None = None,
    accepted_metrics_out: dict[tuple[int, int, int, int], dict] | None = None,
) -> list[tuple[float, tuple[int, int, int, int], str, np.ndarray]]:
    """Segment individual leaves using edge-carved foliage masking + local-maxima Watershed.

    Zoomed-in guard: if the uncarved foliage mask consists of 1-2 compact dominant connected
    components (accounting for >= 72% of all foliage pixels), return them intact rather
    than letting internal leaf veins/lesions trigger Watershed over-segmentation.
    """
    rgb = np.array(image.convert("RGB"))
    img_h, img_w = rgb.shape[:2]
    img_area = max(1, img_w * img_h)

    base_mask, sep_mask = _edge_separated_foliage_mask(rgb)
    fg_pixels = int(np.sum(base_mask > 0))
    if fg_pixels / img_area < 0.05:
        return []

    # Check whether this is a zoomed-in 1- or 2-leaf shot before carving internal veins
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(base_mask, connectivity=8)
    if n_cc > 1:
        # Sort non-background components by pixel area descending
        comp_areas = sorted(
            ((int(cc_stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_cc)),
            reverse=True,
        )
        major_comps = [(area, idx) for area, idx in comp_areas if (area / img_area) >= 0.08]
        if 1 <= len(major_comps) <= 2:
            major_sum = sum(area for area, _ in major_comps)
            if major_sum / max(1, fg_pixels) >= 0.72:
                zoomed_candidates: list[tuple[float, tuple[int, int, int, int], str, np.ndarray]] = []
                for area, idx in major_comps:
                    x1 = int(cc_stats[idx, cv2.CC_STAT_LEFT])
                    y1 = int(cc_stats[idx, cv2.CC_STAT_TOP])
                    bw = int(cc_stats[idx, cv2.CC_STAT_WIDTH])
                    bh = int(cc_stats[idx, cv2.CC_STAT_HEIGHT])
                    x2, y2 = x1 + bw, y1 + bh
                    ratio = (bw * bh) / img_area
                    if ratio < min_box_ratio or ratio > max_box_ratio or bw < 28 or bh < 28:
                        continue
                    comp_mask = (cc_labels == idx).astype(np.uint8) * 255
                    patch_rgb = rgb[y1:y2, x1:x2]
                    patch_mask = comp_mask[y1:y2, x1:x2]
                    solidity = float(np.mean(patch_mask > 0))
                    # Sprawling whole-canopy meshes span >75% with Swiss-cheese gaps (solidity < 0.44);
                    # only treat dense intact blobs as genuine zoomed-in 1- or 2-leaf close-ups.
                    if ratio > 0.75 and solidity < 0.44:
                        continue
                    fruit_info = _analyze_fruit_metrics(patch_rgb, patch_mask)
                    if fruit_info["is_fruit"]:
                        if rejected_out is not None:
                            rejected_out.append({
                                "bbox": (x1, y1, x2, y2),
                                "source": "cv_zoomed_guard",
                                "label": "smooth_fruit_rejected",
                                **fruit_info,
                            })
                        continue
                    is_dead_leaf = _is_dead_foliage_valid(patch_rgb, patch_mask)
                    px, py = max(4, int(bw * 0.06)), max(4, int(bh * 0.06))
                    cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
                    cx2, cy2 = min(img_w, x2 + px), min(img_h, y2 + py)
                    crop_mask = comp_mask[cy1:cy2, cx1:cx2]
                    score = round(min(0.96, 0.55 + 0.4 * solidity), 4)
                    lbl = "cv_dead_leaf" if is_dead_leaf else "cv_zoomed_leaf"
                    bbox_key = (cx1, cy1, cx2, cy2)
                    if accepted_metrics_out is not None:
                        accepted_metrics_out[bbox_key] = fruit_info
                    zoomed_candidates.append((score, bbox_key, lbl, crop_mask))
                if zoomed_candidates:
                    return zoomed_candidates

    # Distance transform on edge-carved mask with larger spatial peaks to prevent over-fragmentation
    dist = cv2.distanceTransform(sep_mask, cv2.DIST_L2, 5)
    dist_smooth = cv2.GaussianBlur(dist, (7, 7), 0)

    min_dim = min(img_h, img_w)
    peak_k = max(21, (min_dim // 6) | 1)
    dist_thresh = max(4.0, min_dim * 0.011)
    local_max = (dist_smooth == cv2.dilate(dist_smooth, np.ones((peak_k, peak_k), np.uint8))) & (dist_smooth >= dist_thresh)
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
        if ratio < min_box_ratio or ratio > max_box_ratio or bw < 36 or bh < 36:
            continue

        # Filter out overly skinny stems (aspect ratio > 4.2)
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 4.2:
            continue

        # Score by leaf solidity + foliage density, reject soil/stakes & smooth fruits
        solidity = float(np.mean(comp_mask[y1:y2, x1:x2] > 0))
        if solidity < 0.18:
            continue
        patch_rgb = rgb[y1:y2, x1:x2]
        patch_mask = comp_mask[y1:y2, x1:x2]

        is_clutter, clutter_reason = _is_soil_or_non_leaf_clutter(patch_rgb, patch_mask)
        if is_clutter:
            if rejected_out is not None:
                rejected_out.append({
                    "bbox": (x1, y1, x2, y2),
                    "source": "cv_clutter_guard",
                    "label": "soil_or_stake_rejected",
                    "is_fruit": False,
                    "reason": clutter_reason,
                    "circularity": 0.0,
                    "vein_density": 0.0,
                    "aspect_ratio": round(aspect, 3),
                    "mean_texture": 0.0,
                    "smooth_ratio": 0.0,
                    "glossy_ratio": 0.0,
                })
            continue

        fruit_info = _analyze_fruit_metrics(patch_rgb, patch_mask)
        if fruit_info["is_fruit"]:
            if rejected_out is not None:
                rejected_out.append({
                    "bbox": (x1, y1, x2, y2),
                    "source": "cv_watershed",
                    "label": "smooth_fruit_rejected",
                    **fruit_info,
                })
            continue

        is_dead_leaf = _is_dead_foliage_valid(patch_rgb, patch_mask)

        # Pad slightly while keeping the exact pixel mask aligned
        px, py = max(4, int(bw * 0.08)), max(4, int(bh * 0.08))
        cx1, cy1 = max(0, x1 - px), max(0, y1 - py)
        cx2, cy2 = min(img_w, x2 + px), min(img_h, y2 + py)
        crop_mask = comp_mask[cy1:cy2, cx1:cx2]
        dead_bonus = 0.12 if is_dead_leaf else 0.0
        score = round(min(0.96, 0.45 + 0.5 * solidity + dead_bonus), 4)
        label = "cv_dead_leaf" if is_dead_leaf else "cv_watershed_leaf"
        bbox_key = (cx1, cy1, cx2, cy2)
        if accepted_metrics_out is not None:
            accepted_metrics_out[bbox_key] = fruit_info
        candidates.append((score, bbox_key, label, crop_mask))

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
        max_box_ratio: float = 0.95,
        pad_ratio: float = 0.06,
        isolate_background: bool = True,
    ) -> None:
        default_weights = Path(__file__).resolve().parent.parent.parent / "artifacts" / "yolov8s-worldv2.pt"
        env_weights = os.getenv("PHYTOSYNC_YOLO_WORLD_WEIGHTS")
        self.weights_path = str(weights_path or env_weights or default_weights)
        self.prompts = prompts or list(DEFAULT_LEAF_PROMPTS)
        self._active_prompts: list[str] = list(self.prompts)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.min_box_ratio = min_box_ratio
        self.max_box_ratio = max_box_ratio
        self.pad_ratio = pad_ratio
        self.isolate_background = isolate_background
        self.last_triage_stats: dict[str, int] = {"total_candidates_scanned": 0, "selected_for_ai": 0, "skipped_by_triage": 0}
        self.last_diagnostics: dict = {}
        self._model = None
        self._lock = threading.Lock()

    def _build_prompts(self, crop_filter: str | None = None) -> list[str]:
        if not crop_filter:
            return list(self.prompts)
        crop_clean = crop_filter.strip().lower().replace("_", " ")
        specific = [
            f"{crop_clean} leaf",
            f"diseased {crop_clean} leaf",
            f"{crop_clean} foliage",
        ]
        merged = specific + [p for p in self.prompts if p not in specific]
        return merged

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
                self._active_prompts = list(self.prompts)
                self._model = model

    def detect_and_crop(
        self,
        image_bytes: bytes,
        max_leaves: int = 9,
        collect_diagnostics: bool = False,
        crop_filter: str | None = None,
    ) -> list[DetectedLeaf]:
        """Detect individual leaves, produce dual cuts (solid-bg + natural-bg) per leaf (up to 18 total cuts)."""
        self._load()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_w, img_h = image.size
        img_area = max(1, img_w * img_h)
        target_prompts = self._build_prompts(crop_filter)

        with self._lock:
            if target_prompts != self._active_prompts:
                self._model.set_classes(target_prompts)
                self._active_prompts = target_prompts
            results = self._model.predict(
                source=image,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )

        candidates: list[tuple[float, tuple[int, int, int, int], str, np.ndarray | None]] = []
        rejected_candidates: list[dict] = []
        accepted_fruit_metrics: dict[tuple[int, int, int, int], dict] = {}
        raw_yolo_boxes = 0
        detection_source = "yolo_world"

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            raw_yolo_boxes = len(results[0].boxes)
            for box in results[0].boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0].item())
                cls_idx = int(box.cls[0].item()) if box.cls is not None else 0
                label = target_prompts[cls_idx] if 0 <= cls_idx < len(target_prompts) else "leaf"
                if label in FRUIT_PROMPT_LABELS:
                    rejected_candidates.append({
                        "bbox": (max(0, int(x1)), max(0, int(y1)), min(img_w, int(x2)), min(img_h, int(y2))),
                        "source": "yolo_world_prompt",
                        "label": label,
                        "is_fruit": True,
                        "reason": f"yolo_prompt:{label} (conf={conf:.2f})",
                        "circularity": 0.0,
                        "vein_density": 0.0,
                        "aspect_ratio": 1.0,
                        "mean_texture": 0.0,
                        "smooth_ratio": 0.0,
                        "glossy_ratio": 0.0,
                    })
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
                if cx2 - cx1 < 28 or cy2 - cy1 < 28:
                    continue

                crop_rgb = np.array(image.crop((cx1, cy1, cx2, cy2)))
                is_clutter, clutter_reason = _is_soil_or_non_leaf_clutter(crop_rgb)
                if is_clutter:
                    rejected_candidates.append({
                        "bbox": (cx1, cy1, cx2, cy2),
                        "source": "yolo_clutter_guard",
                        "label": label,
                        "is_fruit": False,
                        "reason": clutter_reason,
                        "circularity": 0.0,
                        "vein_density": 0.0,
                        "aspect_ratio": round(max(bw, bh) / max(1.0, min(bw, bh)), 3),
                        "mean_texture": 0.0,
                        "smooth_ratio": 0.0,
                        "glossy_ratio": 0.0,
                    })
                    continue

                fruit_info = _analyze_fruit_metrics(crop_rgb)
                if fruit_info["is_fruit"]:
                    rejected_candidates.append({
                        "bbox": (cx1, cy1, cx2, cy2),
                        "source": "yolo_world_fruit_guard",
                        "label": label,
                        **fruit_info,
                    })
                    continue

                bbox_key = (cx1, cy1, cx2, cy2)
                accepted_fruit_metrics[bbox_key] = fruit_info
                candidates.append((conf, bbox_key, label, None))

        if len(candidates) == 0:
            cv_rejected: list[dict] = []
            cv_metrics: dict[tuple[int, int, int, int], dict] = {}
            cv_candidates = _opencv_split_leaves(
                image,
                max_leaves=max_leaves,
                min_box_ratio=0.008,
                max_box_ratio=self.max_box_ratio,
                rejected_out=cv_rejected,
                accepted_metrics_out=cv_metrics,
            )
            if cv_candidates:
                candidates = cv_candidates
                rejected_candidates.extend(cv_rejected)
                accepted_fruit_metrics.update(cv_metrics)
                detection_source = "opencv_fallback"
        elif len(candidates) < 3:
            # Hybrid YOLO + OpenCV completion:
            # 1) If YOLO boxed a giant canopy (>70%) and OpenCV sees >=3 leaves, replace canopy box.
            # 2) Otherwise (e.g. YOLO found 1-2 leaves and missed neighboring ones), keep YOLO boxes
            #    and merge any non-overlapping OpenCV Watershed leaves (IoU < 0.35 & io_min < 0.55).
            _, (bx1, by1, bx2, by2), _, _ = candidates[0]
            single_ratio = ((bx2 - bx1) * (by2 - by1)) / img_area
            cv_rejected = []
            cv_metrics = {}
            cv_candidates = _opencv_split_leaves(
                image,
                max_leaves=max_leaves,
                min_box_ratio=0.008,
                max_box_ratio=self.max_box_ratio,
                rejected_out=cv_rejected,
                accepted_metrics_out=cv_metrics,
            )
            if len(candidates) == 1 and single_ratio > 0.70 and len(cv_candidates) >= 3:
                candidates = cv_candidates
                rejected_candidates.extend(cv_rejected)
                accepted_fruit_metrics.update(cv_metrics)
                detection_source = "opencv_canopy_split"
            elif cv_candidates:
                added = 0
                for c_item in cv_candidates:
                    _, c_box, c_lbl, _ = c_item
                    # Avoid duplicating a zoomed-in leaf already boxed by YOLO
                    if c_lbl == "cv_zoomed_leaf":
                        overlaps_existing = any(_box_overlap_ratios(c_box, y_box)[0] >= 0.25 or _box_overlap_ratios(c_box, y_box)[1] >= 0.45 for _, y_box, _, _ in candidates)
                    else:
                        overlaps_existing = any(_box_overlap_ratios(c_box, y_box)[0] >= 0.35 or _box_overlap_ratios(c_box, y_box)[1] >= 0.55 for _, y_box, _, _ in candidates)
                    if not overlaps_existing:
                        candidates.append(c_item)
                        if c_box in cv_metrics:
                            accepted_fruit_metrics[c_box] = cv_metrics[c_box]
                        added += 1
                if added > 0:
                    rejected_candidates.extend(cv_rejected)
                    detection_source = "hybrid_yolo_plus_cv"

        ranked = _rank_candidates_by_anomaly(image, candidates)
        total_scanned = len(ranked)
        selected = ranked[:max_leaves]
        self.last_triage_stats = {
            "total_candidates_scanned": total_scanned,
            "selected_for_ai": len(selected),
            "skipped_by_triage": max(0, total_scanned - len(selected)),
        }

        triage_candidates_summary = []
        for rank_i, (c_conf, c_bbox, c_lbl, _c_mask, c_anom, c_reasons) in enumerate(ranked, start=1):
            triage_candidates_summary.append({
                "rank": rank_i,
                "bbox": list(c_bbox),
                "det_confidence": round(float(c_conf), 4),
                "det_label": c_lbl,
                "anomaly_score": float(c_anom),
                "anomaly_reasons": list(c_reasons),
                "selected": rank_i <= max_leaves,
                "fruit_metrics": accepted_fruit_metrics.get(c_bbox, {}),
            })

        rejected_summary = []
        for rej in rejected_candidates:
            rx1, ry1, rx2, ry2 = rej["bbox"]
            rej_entry = {
                "bbox": [rx1, ry1, rx2, ry2],
                "source": rej["source"],
                "label": rej["label"],
                "reason": rej["reason"],
                "circularity": rej["circularity"],
                "vein_density": rej["vein_density"],
                "aspect_ratio": rej["aspect_ratio"],
                "mean_texture": rej["mean_texture"],
                "glossy_ratio": rej["glossy_ratio"],
            }
            if collect_diagnostics and rx2 > rx1 and ry2 > ry1:
                rej_entry["crop_rgb"] = np.array(image.crop((rx1, ry1, rx2, ry2)))
            rejected_summary.append(rej_entry)

        leaf_intermediates: dict[int, dict] = {}
        leaf_severity_visuals: dict[int, dict] = {}

        detected: list[DetectedLeaf] = []
        for idx, (conf, bbox, label, leaf_mask, anomaly_score, anomaly_reasons) in enumerate(selected, start=1):
            natural_crop = image.crop(bbox)
            nat_buf = io.BytesIO()
            natural_crop.save(nat_buf, format="JPEG", quality=92)

            if self.isolate_background:
                if collect_diagnostics:
                    solid_crop, inter_dict = isolate_leaf_on_solid_bg(
                        natural_crop,
                        leaf_mask=leaf_mask,
                        return_intermediates=True,
                    )
                    inter_dict["natural_rgb"] = np.array(natural_crop.convert("RGB"))
                    leaf_intermediates[idx] = inter_dict
                else:
                    solid_crop = isolate_leaf_on_solid_bg(natural_crop, leaf_mask=leaf_mask)
            else:
                solid_crop = natural_crop
                if collect_diagnostics:
                    nat_arr = np.array(natural_crop.convert("RGB"))
                    full_m = np.full(nat_arr.shape[:2], 255, dtype=np.uint8)
                    leaf_intermediates[idx] = {
                        "original_rgb": nat_arr,
                        "retinex_rgb": _apply_retinex(nat_arr),
                        "initial_mask": full_m,
                        "grabcut_mask": full_m,
                        "balanced_rgb": nat_arr,
                        "solid_rgb": nat_arr,
                        "natural_rgb": nat_arr,
                        "mask_fg_ratio": 1.0,
                    }

            # M3: Compute disease severity on the isolated crop
            crop_rgb_arr = np.array(solid_crop.convert("RGB"))
            sev_mask = _foliage_mask_lab_hsv(crop_rgb_arr)
            severity_data = compute_severity_index(crop_rgb_arr, sev_mask)
            if collect_diagnostics:
                sev_masks = compute_severity_masks(crop_rgb_arr, sev_mask)
                leaf_severity_visuals[idx] = {
                    "solid_rgb": crop_rgb_arr,
                    "valid": sev_masks["valid"],
                    "chlorosis": sev_masks["chlorosis"],
                    "necrotic_ab": sev_masks["necrotic_ab"],
                    "dark_necrosis": sev_masks["dark_necrosis"],
                }

            buf = io.BytesIO()
            solid_crop.save(buf, format="JPEG", quality=92)
            detected.append(
                DetectedLeaf(
                    index=idx,
                    bbox=bbox,
                    det_confidence=round(conf, 4),
                    det_label=label,
                    crop_bytes=buf.getvalue(),
                    natural_crop_bytes=nat_buf.getvalue(),
                    anomaly_score=anomaly_score,
                    anomaly_reasons=anomaly_reasons,
                    severity=severity_data,
                )
            )

        self.last_diagnostics = {
            "detection_source": detection_source,
            "raw_yolo_boxes": raw_yolo_boxes,
            "rejected_count": len(rejected_summary),
            "rejected_candidates": rejected_summary,
            "triage_candidates": triage_candidates_summary,
            "leaf_intermediates": leaf_intermediates if collect_diagnostics else {},
            "leaf_severity_visuals": leaf_severity_visuals if collect_diagnostics else {},
        }
        return detected
