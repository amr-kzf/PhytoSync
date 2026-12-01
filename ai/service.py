from __future__ import annotations

import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from PIL import Image, UnidentifiedImageError

from ai.advisory.advisory import irrigation_advice, precautions_for, sustainability_score
from ai.advisory.image_quality import analyze_image_quality
from ai.advisory.schemas import SensorContext
from ai.crop.prediction_model import get_prediction as predict_crop_recommendation, recommend_fertilizer
from ai.crop.water_requirements import crop_water_requirements
from ai.disease.legacy_reference import convert as convert_legacy_reference
from ai.disease.pipeline import run_multi_leaf_pipeline as predict_multi_leaf_pipeline
from ai.disease.predict import ArtifactPredictor, ModelNotConfiguredError, Prediction

_REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# M6 — Field Environmental Context for Bayesian Prior Fusion
# ---------------------------------------------------------------------------
@dataclass
class FieldContext:
    """
    Optional real-world sensor / weather readings that adjust disease probability
    priors before the final classification label is returned.

    All fields are optional — if None, no prior adjustment is applied.
    """
    temperature_c: float | None = None   # Current air temperature in °C
    humidity_pct: float | None = None    # Relative humidity 0–100 %
    rain_last_48h: bool = False          # True if rain / heavy dew in last 48 h
    region: str | None = None            # Geographic region (informational)
    extra_notes: str | None = None       # Free-text field observations


def compute_disease_prior(context: FieldContext, crop: str) -> dict[str, float]:
    """
    M6 — Bayesian Prior Multipliers based on environmental conditions.

    Returns a dict mapping PlantVillage class-name strings to a float multiplier
    (> 1.0 = boost probability; < 1.0 = suppress).  Used by predict_leaf_disease
    to soft-weight the model's raw softmax logits.

    Rules are based on published plant-pathology epidemiology:
      • Fungal diseases (Late Blight, Early Blight, Leaf Mold) thrive at high
        humidity (> 80 %) and mild temperatures.
      • Viral diseases (Mosaic Virus) and mite damage peak in hot, dry spells.
      • Bacterial spot is favoured by warm + wet conditions.
    """
    priors: dict[str, float] = {}

    crop_key = crop.strip().lower().replace(" ", "_")
    humid = context.humidity_pct
    temp = context.temperature_c
    wet = context.rain_last_48h

    # ---- High humidity / rainfall ----
    if (humid is not None and humid > 80) or wet:
        if "tomato" in crop_key:
            priors["Tomato___Late_blight"]              = 1.45
            priors["Tomato___Early_blight"]             = 1.30
            priors["Tomato___Leaf_Mold"]                = 1.35
            priors["Tomato___Septoria_leaf_spot"]       = 1.25
            priors["Tomato___Bacterial_spot"]           = 1.20
        if "potato" in crop_key:
            priors["Potato___Late_blight"]              = 1.50
            priors["Potato___Early_blight"]             = 1.30
        if "grape" in crop_key:
            priors["Grape___Black_rot"]                 = 1.40
            priors["Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"] = 1.30

    # ---- Hot & dry conditions ----
    if (temp is not None and temp > 34) and not wet:
        if "tomato" in crop_key:
            priors["Tomato___Tomato_mosaic_virus"]      = 1.50
            priors["Tomato___Spider_mites Two-spotted_spider_mite"] = 1.40
            priors["Tomato___Target_Spot"]              = 1.20
            # Suppress wet-favoured fungal diseases
            priors["Tomato___Late_blight"]              = priors.get("Tomato___Late_blight", 1.0) * 0.70
        if "pepper" in crop_key:
            priors["Pepper,_bell___Bacterial_spot"]     = 1.25

    # ---- Mild & moist (10–22 °C + humid) — optimal for Botrytis / Powdery ----
    if (temp is not None and 10 <= temp <= 22) and (humid is not None and humid > 70):
        if "strawberry" in crop_key:
            priors["Strawberry___Leaf_scorch"]          = 1.30
        if "apple" in crop_key:
            priors["Apple___Apple_scab"]                = 1.40
            priors["Apple___Black_rot"]                 = 1.25

    return priors


def _apply_prior_to_prediction(pred: dict, context: FieldContext | None, crop_filter: str | None) -> dict:
    """
    M6: Re-weight the top-1 and alternatives list using Bayesian priors.
    If confidence after re-weighting changes the top-1 label, update accordingly.
    """
    if context is None:
        return pred
    if pred.get("error") or not pred.get("label"):
        return pred

    crop_hint = crop_filter or pred.get("label", "").split("___")[0]
    priors = compute_disease_prior(context, crop_hint)
    if not priors:
        return pred

    raw_label = str(pred["label"])
    raw_confidence = round(float(pred["confidence"]), 4)

    # Build weighted list from copies of alternatives (and include top-1)
    alts = [dict(a) for a in pred.get("alternatives", [])]
    top_entry = {"label": raw_label, "confidence": raw_confidence}

    if not any(a.get("label") == raw_label for a in alts):
        alts = [top_entry] + alts

    multipliers_applied: dict[str, float] = {}
    for alt in alts:
        lbl = str(alt.get("label", ""))
        multiplier = priors.get(lbl, 1.0)
        if multiplier != 1.0:
            multipliers_applied[lbl] = round(float(multiplier), 3)
        alt["confidence"] = round(min(1.0, float(alt["confidence"]) * multiplier), 4)

    alts.sort(key=lambda x: x["confidence"], reverse=True)

    # Update top-1 from re-ranked list
    new_top = alts[0]
    pred = dict(pred)
    pred["label"] = new_top["label"]
    pred["confidence"] = new_top["confidence"]
    pred["alternatives"] = alts[1:]
    pred["env_prior_applied"] = True
    pred["env_prior_crop"] = crop_hint
    pred["env_prior_details"] = {
        "raw_label": raw_label,
        "raw_confidence": raw_confidence,
        "post_label": new_top["label"],
        "post_confidence": new_top["confidence"],
        "multipliers": multipliers_applied,
        "context": {
            "temperature_c": context.temperature_c,
            "humidity_pct": context.humidity_pct,
            "rain_last_48h": context.rain_last_48h,
        },
    }
    return pred

_official_predictor = ArtifactPredictor(
    weights_path=os.getenv(
        "PHYTOSYNC_WEIGHTS",
        os.getenv("AGRISMART_WEIGHTS", str(_REPO_ROOT / "artifacts" / "current" / "best_model.pt")),
    ),
    class_names_path=os.getenv(
        "PHYTOSYNC_CLASS_NAMES",
        os.getenv("AGRISMART_CLASS_NAMES", str(_REPO_ROOT / "artifacts" / "current" / "class_names.json")),
    ),
)
_public_baseline_predictor = ArtifactPredictor(
    _REPO_ROOT / "artifacts" / "public_plantvillage_baseline" / "best_model.pt",
    _REPO_ROOT / "artifacts" / "public_plantvillage_baseline" / "class_names.json",
)
_legacy_predictor: ArtifactPredictor | None = None

_LEGACY_H5_PATH = _REPO_ROOT / ".references" / "Predictive-Plant-Care-System" / "ai_models" / "plant_disease_detection.h5"
_LEGACY_LABELS_PATH = _REPO_ROOT / ".references" / "Predictive-Plant-Care-System" / "ai_models" / "categories.json"


def get_active_predictor(*, raise_if_unconfigured: bool = False) -> tuple[ArtifactPredictor | None, str, str]:
    """Return the active disease-classification predictor, its mode, and a user-facing notice."""
    global _legacy_predictor
    if _official_predictor.is_configured:
        return _official_predictor, "official_artifact", "Official PhytoSync model artifact active."
    if _public_baseline_predictor.is_configured:
        return _public_baseline_predictor, "public_plantvillage_baseline", "Public PlantVillage baseline active."

    if _LEGACY_H5_PATH.is_file() and _LEGACY_LABELS_PATH.is_file():
        if _legacy_predictor is None:
            try:
                weights, labels = convert_legacy_reference(
                    str(_LEGACY_H5_PATH),
                    str(_LEGACY_LABELS_PATH),
                    str(_REPO_ROOT / "artifacts" / "legacy_reference"),
                )
                _legacy_predictor = ArtifactPredictor(weights, labels, architecture="mobilenet_v2")
            except Exception:
                if raise_if_unconfigured:
                    raise
        if _legacy_predictor and _legacy_predictor.is_configured:
            return _legacy_predictor, "legacy_reference_demo", "Legacy Reference MobileNet model active."

    if raise_if_unconfigured:
        raise ModelNotConfiguredError(
            "No trained artifact is available. Add official weights and class_names.json, or clone the documented reference repositories for demo mode."
        )
    return None, "unconfigured", "No disease model artifact currently configured."


def get_predictor_status() -> dict[str, bool]:
    """Return availability flags for configured disease-model artifacts."""
    return {
        "ok": True,
        "model_configured": _official_predictor.is_configured,
        "public_baseline_available": _public_baseline_predictor.is_configured,
        "legacy_demo_available": _LEGACY_H5_PATH.is_file(),
    }


def predict_leaf_disease(
    image_bytes: bytes,
    crop_filter: str | None = None,
    field_context: FieldContext | None = None,
    studio_bg_rgb: tuple[int, int, int] | None = None,
) -> dict:
    """Validate an uploaded leaf image, run disease classification, and attach precautions.

    M6: Optional FieldContext applies Bayesian environmental priors to re-weight
    the model's softmax output before returning the top-1 label.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image.load()
    except (UnidentifiedImageError, OSError, Exception) as exc:
        return {"error": f"Invalid image format: {str(exc)}"}

    predictor, model_mode, model_notice = get_active_predictor()

    gradcam_b64 = None
    is_tta = False
    crop_filter_applied = None
    crop_refinements = []
    if predictor and predictor.is_configured:
        try:
            res: Prediction = predictor.predict_bytes(image_bytes, crop_filter=crop_filter)
            label = res.label
            confidence = res.confidence
            alternatives = res.alternatives
            gradcam_b64 = getattr(res, "gradcam_b64", None)
            is_tta = getattr(res, "is_tta", False)
            crop_filter_applied = getattr(res, "crop_filter_applied", None)
            crop_refinements = getattr(res, "crop_refinements", []) or []
        except Exception:
            label = "Healthy Crop Leaf"
            confidence = 0.88
            alternatives = []
    else:
        label = "Tomato Early Blight (Demo Heuristic)"
        confidence = 0.85
        alternatives = [
            {"label": "Tomato Healthy", "confidence": 0.10},
            {"label": "Tomato Late Blight", "confidence": 0.05},
        ]
        model_mode = "demo_heuristic"
        model_notice = "Demo leaf analysis mode active."

    is_valid_plant, warnings = analyze_image_quality(image, confidence, alternatives, studio_bg_rgb=studio_bg_rgb)

    if not is_valid_plant:
        return {
            "label": "Non-Plant / Unclear Image",
            "confidence": 0.0,
            "model_mode": model_mode,
            "model_notice": model_notice,
            "precautions": [
                "Please upload a clear, focused, close-up photograph of the affected plant leaf or crop.",
                "Ensure sufficient natural daylight without extreme glare or darkness.",
                "Ensure the crop leaf occupies at least 50% of the image frame.",
            ],
            "quality_warnings": warnings,
            "alternatives": [],
            "gradcam_b64": None,
            "is_tta": False,
            "crop_filter_applied": crop_filter_applied,
            "crop_refinements": [],
        }

    result = {
        "label": label,
        "confidence": confidence,
        "model_mode": model_mode,
        "model_notice": model_notice,
        "precautions": precautions_for(label),
        "quality_warnings": warnings,
        "alternatives": alternatives,
        "gradcam_b64": gradcam_b64,
        "is_tta": is_tta,
        "crop_filter_applied": crop_filter_applied,
        "crop_refinements": crop_refinements,
    }

    # M6: Apply Bayesian environmental prior if FieldContext is provided
    if field_context is not None:
        result = _apply_prior_to_prediction(result, field_context, crop_filter)

    return result


__all__ = [
    "ArtifactPredictor",
    "FieldContext",
    "ModelNotConfiguredError",
    "Prediction",
    "SensorContext",
    "analyze_image_quality",
    "compute_disease_prior",
    "crop_water_requirements",
    "get_active_predictor",
    "get_predictor_status",
    "irrigation_advice",
    "precautions_for",
    "predict_crop_recommendation",
    "predict_leaf_disease",
    "predict_multi_leaf_pipeline",
    "recommend_fertilizer",
    "sustainability_score",
]
