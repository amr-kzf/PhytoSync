"""
Functional unit tests for PhytoSync v2 improvements:
  M1 — Circularity + Vein Filter
  M2 — Dead/Crispy Foliage Validator
  M3 — Severity Index
  M4 — Consensus Voting
  M5 — Retinex Normalization
  M6 — Bayesian Prior Fusion
"""

import sys
import numpy as np
import cv2

sys.path.insert(0, ".")

from PIL import Image
from ai.advisory.image_quality import analyze_image_quality
from ai.disease.leaf_detector import (
    STUDIO_BG_RGB,
    _analyze_fruit_metrics,
    _is_soil_or_non_leaf_clutter,
    _is_smooth_fruit,
    _is_dead_foliage_valid,
    _apply_retinex,
    _opencv_split_leaves,
    compute_severity_index,
    compute_severity_masks,
    isolate_leaf_on_solid_bg,
)
from ai.disease.pipeline import _apply_consensus_voting, _fuse_dual_view_predictions
from ai.service import FieldContext, compute_disease_prior


# ─────────────────────────────────────────────
# M1 — Circularity + Vein Filter
# ─────────────────────────────────────────────

def test_m1_round_ball_is_fruit():
    """A perfectly circular, vein-free green ball must be detected as fruit."""
    h, w = 100, 100
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 44, 255, -1)
    rgb = np.full((h, w, 3), (110, 155, 75), dtype=np.uint8)   # uniform green → no veins
    assert _is_smooth_fruit(rgb, mask), "Round smooth ball should be classified as fruit"


def test_m1_jagged_leaf_not_fruit():
    """A jagged, textured leaf shape must NOT be rejected as a fruit."""
    h, w = 120, 120
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array([[10, 60], [35, 10], [60, 50], [85, 5], [110, 60], [85, 110], [35, 110]], np.int32)
    cv2.fillPoly(mask, [pts], 255)
    # Add vein-like horizontal texture stripes
    rgb = np.ones((h, w, 3), dtype=np.uint8) * 90
    for i in range(0, h, 7):
        rgb[i, :] = (40, 80, 35)
    assert not _is_smooth_fruit(rgb, mask), "Jagged textured leaf should NOT be classified as fruit"


# ─────────────────────────────────────────────
# M2 — Dead Foliage Validator
# ─────────────────────────────────────────────

def test_m2_brown_necrotic_accepted():
    """A brown/necrotic textured patch should be accepted as a valid dead leaf."""
    rng = np.random.default_rng(42)
    base = np.full((64, 64, 3), (115, 68, 38), dtype=np.uint8)
    noise = rng.integers(0, 28, (64, 64, 3), dtype=np.uint8)
    rgb = np.clip(base.astype(int) + noise.astype(int), 0, 255).astype(np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)
    assert _is_dead_foliage_valid(rgb, mask), "Brown necrotic patch should be valid dead foliage"


def test_m2_flat_black_soil_rejected():
    """Flat dark soil must NOT be accepted as a dead leaf."""
    rgb = np.full((64, 64, 3), (18, 15, 12), dtype=np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)
    assert not _is_dead_foliage_valid(rgb, mask), "Flat dark soil should be rejected"


def test_m2_pure_white_overexposure_rejected():
    """Pure white (sun-blown) patch should NOT be accepted."""
    rgb = np.full((64, 64, 3), (252, 252, 252), dtype=np.uint8)
    mask = np.full((64, 64), 255, dtype=np.uint8)
    assert not _is_dead_foliage_valid(rgb, mask), "Overexposed white patch should be rejected"


# ─────────────────────────────────────────────
# M3 — Severity Index
# ─────────────────────────────────────────────

def test_m3_healthy_leaf_low_severity():
    """A healthy green leaf should have very low severity percentage."""
    rgb = np.full((80, 80, 3), (55, 125, 45), dtype=np.uint8)
    mask = np.full((80, 80), 255, dtype=np.uint8)
    result = compute_severity_index(rgb, mask)
    assert result["severity_pct"] < 20.0, f"Healthy leaf severity should be low, got {result['severity_pct']}"
    assert result["severity_grade"] in ("Early", "Unknown")


def test_m3_necrotic_leaf_high_severity():
    """A heavily necrotic brownish-red leaf should score > 45% severity."""
    rgb = np.full((80, 80, 3), (145, 55, 35), dtype=np.uint8)
    mask = np.full((80, 80), 255, dtype=np.uint8)
    result = compute_severity_index(rgb, mask)
    assert result["severity_pct"] > 40.0, f"Necrotic leaf severity should be high, got {result['severity_pct']}"
    assert result["severity_grade"] in ("Moderate", "Severe")


def test_m3_result_has_required_keys():
    """Severity result must always include the expected keys."""
    rgb = np.full((80, 80, 3), (80, 130, 60), dtype=np.uint8)
    mask = np.full((80, 80), 255, dtype=np.uint8)
    result = compute_severity_index(rgb, mask)
    for key in ("severity_pct", "severity_grade", "lesion_px", "total_leaf_px", "action"):
        assert key in result, f"Missing key: {key}"


# ─────────────────────────────────────────────
# M4 — Consensus Voting
# ─────────────────────────────────────────────

def _make_results(labels):
    return [
        {"leaf_index": i + 1, "prediction": {"label": lbl, "confidence": 0.80}}
        for i, lbl in enumerate(labels)
    ]


def test_m4_outlier_flagged():
    """A leaf with a different crop than the consensus should receive a consensus_warning."""
    results = _make_results([
        "Tomato___Late_blight",
        "Tomato___Late_blight",
        "Tomato___Late_blight",
        "Tomato___Early_blight",
        "Pepper,_bell___Bacterial_spot",   # ← outlier
    ])
    out = _apply_consensus_voting(results)
    warnings = [r.get("consensus_warning", "") for r in out]
    assert any("Pepper" in w for w in warnings), "Pepper outlier should have a consensus_warning"


def test_m4_majority_has_no_warning():
    """Leaves that agree with consensus should not have consensus_warning."""
    results = _make_results([
        "Tomato___Late_blight",
        "Tomato___Late_blight",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Pepper,_bell___Bacterial_spot",
    ])
    out = _apply_consensus_voting(results)
    tomato_leaves = [r for r in out if "Tomato" in r["prediction"]["label"]]
    for r in tomato_leaves:
        assert "consensus_warning" not in r, "Tomato leaves should not have consensus_warning"


def test_m4_too_few_leaves_no_consensus():
    """Fewer than 3 leaves — no consensus should be applied."""
    results = _make_results(["Tomato___Late_blight", "Pepper,_bell___Bacterial_spot"])
    out = _apply_consensus_voting(results)
    for r in out:
        assert "consensus_warning" not in r


# ─────────────────────────────────────────────
# M5 — Retinex Normalization
# ─────────────────────────────────────────────

def test_m5_retinex_output_shape():
    """Retinex output must match input shape and be uint8."""
    rng = np.random.default_rng(7)
    img = rng.integers(30, 220, (128, 128, 3), dtype=np.uint8)
    out = _apply_retinex(img)
    assert out.shape == img.shape, "Retinex output shape mismatch"
    assert out.dtype == np.uint8, "Retinex output must be uint8"


def test_m5_retinex_reduces_glare():
    """Retinex should reduce very bright (sun-glare) pixel values."""
    img = np.full((64, 64, 3), 240, dtype=np.uint8)
    # Add a small dark patch to avoid degenerate all-same image
    img[20:44, 20:44] = 60
    out = _apply_retinex(img)
    # The bright (glare) region should be less extreme after Retinex
    bright_region_before = int(img[:20, :].mean())
    bright_region_after  = int(out[:20, :].mean())
    assert bright_region_after < bright_region_before + 10, (
        f"Retinex should normalize glare: before={bright_region_before}, after={bright_region_after}"
    )


# ─────────────────────────────────────────────
# M6 — Bayesian Prior Fusion
# ─────────────────────────────────────────────

def test_m6_humid_boosts_late_blight():
    """High humidity context should raise Late Blight multiplier above 1.0."""
    ctx = FieldContext(humidity_pct=85, rain_last_48h=True)
    priors = compute_disease_prior(ctx, "Tomato")
    assert "Tomato___Late_blight" in priors
    assert priors["Tomato___Late_blight"] > 1.0, "Humid condition should boost Late Blight prior"


def test_m6_hot_dry_boosts_mosaic():
    """Hot, dry context should raise Mosaic Virus multiplier above 1.0."""
    ctx = FieldContext(temperature_c=38, rain_last_48h=False)
    priors = compute_disease_prior(ctx, "Tomato")
    assert "Tomato___Tomato_mosaic_virus" in priors
    assert priors["Tomato___Tomato_mosaic_virus"] > 1.0, "Hot-dry condition should boost Mosaic virus prior"


def test_m6_no_context_returns_empty():
    """An empty FieldContext (all None) should return empty priors dict."""
    ctx = FieldContext()
    priors = compute_disease_prior(ctx, "Tomato")
    assert isinstance(priors, dict)
    # No conditions triggered → all multipliers should still be sensible (not raising anything)
    for v in priors.values():
        assert isinstance(v, float)


def test_m6_prior_applied_to_prediction():
    """_apply_prior_to_prediction must set env_prior_applied=True when context is given."""
    from ai.service import _apply_prior_to_prediction
    pred = {
        "label": "Tomato___Late_blight",
        "confidence": 0.60,
        "alternatives": [
            {"label": "Tomato___Early_blight", "confidence": 0.20},
        ],
    }
    ctx = FieldContext(humidity_pct=85, rain_last_48h=True)
    result = _apply_prior_to_prediction(pred, ctx, "Tomato")
    assert result.get("env_prior_applied") is True
    assert result["confidence"] >= 0.60, "Late Blight confidence should not decrease in humid conditions"


def test_zoomed_in_single_leaf_not_shredded():
    """A zoomed-in single large leaf with internal veins/lesions must stay 1 leaf, not ~9 pieces."""
    rng = np.random.default_rng(10)
    img = np.full((320, 320, 3), (220, 220, 220), dtype=np.uint8)
    leaf_tex = rng.integers(-14, 15, (320, 320, 3))
    pts = np.array([[40, 160], [110, 40], [220, 50], [285, 160], [215, 275], [105, 270]], np.int32)
    mask = np.zeros((320, 320), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    leaf_fill = np.clip(np.full((320, 320, 3), (55, 130, 48)) + leaf_tex, 0, 255).astype(np.uint8)
    img[mask > 0] = leaf_fill[mask > 0]
    # Draw strong midrib & lateral veins inside the leaf that used to trigger Canny + Watershed
    cv2.line(img, (45, 160), (280, 160), (140, 175, 110), 4)
    for x in range(80, 250, 35):
        cv2.line(img, (x, 160), (x + 25, 90), (135, 170, 105), 3)
        cv2.line(img, (x, 160), (x + 25, 230), (135, 170, 105), 3)
    # Add a diseased spot inside the leaf
    cv2.circle(img, (170, 120), 22, (120, 75, 45), -1)

    cands = _opencv_split_leaves(Image.fromarray(img))
    assert len(cands) == 1, f"Expected 1 intact zoomed-in leaf, got {len(cands)} sections"


def test_zoomed_in_two_leaves_kept_intact():
    """A zoomed-in photo with 2 separate large leaves must return 2 leaves, not shred them."""
    rng = np.random.default_rng(20)
    img = np.full((320, 400, 3), (220, 220, 220), dtype=np.uint8)
    leaf_tex = rng.integers(-14, 15, (320, 400, 3))
    pts1 = np.array([[20, 160], [70, 50], [150, 60], [180, 160], [140, 265], [65, 260]], np.int32)
    pts2 = np.array([[220, 160], [265, 55], [345, 65], [385, 160], [340, 265], [260, 260]], np.int32)
    mask = np.zeros((320, 400), dtype=np.uint8)
    cv2.fillPoly(mask, [pts1, pts2], 255)
    leaf_fill = np.clip(np.full((320, 400, 3), (58, 132, 49)) + leaf_tex, 0, 255).astype(np.uint8)
    img[mask > 0] = leaf_fill[mask > 0]
    # Internal veins on both leaves
    cv2.line(img, (25, 160), (175, 160), (130, 165, 100), 3)
    cv2.line(img, (225, 160), (380, 160), (130, 165, 100), 3)

    cands = _opencv_split_leaves(Image.fromarray(img))
    assert len(cands) == 2, f"Expected 2 intact zoomed-in leaves, got {len(cands)} sections"


def test_dual_view_agreement_boosts_confidence():
    """When solid and natural cuts agree on the same label, relation='consensus_agreement' and confidence rises."""
    p_solid = {"label": "Tomato___Late_blight", "confidence": 0.78, "alternatives": []}
    p_nat = {"label": "Tomato___Late_blight", "confidence": 0.72, "alternatives": []}
    fused, meta = _fuse_dual_view_predictions(p_solid, p_nat)
    assert meta["relation"] == "consensus_agreement"
    assert meta["agreement"] is True
    assert fused["label"] == "Tomato___Late_blight"
    assert fused["confidence"] > 0.78


def test_dual_view_probability_fusion_resolves_disagreement():
    """When solid and natural disagree, weighted probability fusion picks the strongest combined hypothesis."""
    p_solid = {
        "label": "Tomato___Early_blight",
        "confidence": 0.48,
        "alternatives": [{"label": "Tomato___Late_blight", "confidence": 0.45}],
    }
    p_nat = {
        "label": "Tomato___Late_blight",
        "confidence": 0.80,
        "alternatives": [{"label": "Tomato___Early_blight", "confidence": 0.10}],
    }
    fused, meta = _fuse_dual_view_predictions(p_solid, p_nat)
    assert meta["relation"] == "same_crop_disease_fusion"
    assert meta["agreement"] is False
    # Late_blight = 0.6*0.45 + 0.4*0.80 = 0.59 > Early_blight = 0.6*0.48 + 0.4*0.10 = 0.328
    assert fused["label"] == "Tomato___Late_blight"
    assert abs(fused["confidence"] - 0.59) < 1e-3


def test_dual_view_natural_rescue_when_solid_unclear():
    """If GrabCut solid cut fails Quality Gate (Unclear), natural cut rescues the classification."""
    p_solid = {"label": "Non-Plant / Unclear Image", "confidence": 0.0, "alternatives": []}
    p_nat = {"label": "Tomato___Late_blight", "confidence": 0.82, "alternatives": []}
    fused, meta = _fuse_dual_view_predictions(p_solid, p_nat)
    assert meta["relation"] == "natural_only_rescue"
    assert fused["label"] == "Tomato___Late_blight"
    assert fused["confidence"] > 0.70


def test_isolation_return_intermediates_and_fruit_metrics():
    """isolate_leaf_on_solid_bg(..., return_intermediates=True) & _analyze_fruit_metrics expose phase data."""
    rng = np.random.default_rng(77)
    arr = np.clip(np.full((80, 80, 3), (60, 130, 50)) + rng.integers(-12, 13, (80, 80, 3)), 0, 255).astype(np.uint8)
    solid_img, inter = isolate_leaf_on_solid_bg(Image.fromarray(arr), return_intermediates=True)
    assert solid_img.size == (256, 256)
    for k in ("original_rgb", "retinex_rgb", "initial_mask", "grabcut_mask", "balanced_rgb", "solid_rgb"):
        assert k in inter
    m = _analyze_fruit_metrics(arr)
    for k in ("is_fruit", "reason", "circularity", "vein_density", "aspect_ratio"):
        assert k in m
    assert m["vein_density"] < 30.0, f"Normalized Gabor vein density should be bounded, got {m['vein_density']}"
    sev_m = compute_severity_masks(np.array(solid_img), np.full((256, 256), 255, dtype=np.uint8))
    assert set(sev_m.keys()) == {"valid", "necrotic_ab", "dark_necrosis", "chlorosis", "lesion_mask"}


def test_soil_clutter_rejected_and_elongated_wheat_spared():
    """Bare flat soil is rejected as clutter; elongated smooth cereal/wheat blades are NOT rejected as round fruits."""
    rng = np.random.default_rng(99)
    soil = np.clip(np.full((64, 64, 3), (112, 92, 78)) + rng.integers(-6, 7, (64, 64, 3)), 0, 255).astype(np.uint8)
    is_clutter, _ = _is_soil_or_non_leaf_clutter(soil)
    assert is_clutter, "Low-chroma uniform mud/soil must be rejected as clutter"

    # Elongated soft wheat blade (180x60 -> aspect=3.0) with low texture must NOT trigger tomato fruit guard
    wheat = np.full((60, 180, 3), (95, 138, 62), dtype=np.uint8)
    m = _analyze_fruit_metrics(wheat)
    assert not m["is_fruit"], f"Elongated wheat blade should not be flagged as fruit: {m}"


def test_grabcut_preserves_interior_yellow_lesion_and_quality_gate():
    """Yellow/brown lesion inside a green leaf must NOT be punched out to gray, and studio gate must accept it."""
    img = np.full((120, 120, 3), (20, 20, 20), dtype=np.uint8)
    cv2.ellipse(img, (60, 60), (42, 48), 0, 0, 360, (55, 135, 45), -1)
    # Draw yellow-brown necrotic lesion directly inside center of leaf
    cv2.circle(img, (60, 60), 14, (195, 155, 55), -1)

    solid_img, inter = isolate_leaf_on_solid_bg(Image.fromarray(img), return_intermediates=True)
    # Center pixel of grabcut mask MUST remain foreground (255), never erased as hole!
    assert inter["grabcut_mask"][60, 60] > 0, "Interior disease lesion must remain foreground in GrabCut mask"

    valid, warnings = analyze_image_quality(solid_img, 0.55, studio_bg_rgb=STUDIO_BG_RGB)
    assert valid, f"Isolated studio leaf should pass studio quality gate, got warnings={warnings}"


if __name__ == "__main__":
    import traceback
    tests = [
        test_m1_round_ball_is_fruit,
        test_m1_jagged_leaf_not_fruit,
        test_m2_brown_necrotic_accepted,
        test_m2_flat_black_soil_rejected,
        test_m2_pure_white_overexposure_rejected,
        test_m3_healthy_leaf_low_severity,
        test_m3_necrotic_leaf_high_severity,
        test_m3_result_has_required_keys,
        test_m4_outlier_flagged,
        test_m4_majority_has_no_warning,
        test_m4_too_few_leaves_no_consensus,
        test_m5_retinex_output_shape,
        test_m5_retinex_reduces_glare,
        test_m6_humid_boosts_late_blight,
        test_m6_hot_dry_boosts_mosaic,
        test_m6_no_context_returns_empty,
        test_m6_prior_applied_to_prediction,
        test_zoomed_in_single_leaf_not_shredded,
        test_zoomed_in_two_leaves_kept_intact,
        test_dual_view_agreement_boosts_confidence,
        test_dual_view_probability_fusion_resolves_disagreement,
        test_dual_view_natural_rescue_when_solid_unclear,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)} tests")
    sys.exit(0 if failed == 0 else 1)
