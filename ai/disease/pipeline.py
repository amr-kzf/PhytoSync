"""Threaded two-stage multi-leaf detection and disease classification pipeline.

Improvements (v2):
  M3 — Severity index (severity_pct / grade / action) surfaced in every leaf result.
  M4 — Crop Consensus Voting: outlier leaves whose detected crop-type contradicts the
       field-level majority are flagged with a consensus_warning.
"""

from __future__ import annotations

import base64
import io
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw

from ai.disease.leaf_detector import DetectedLeaf, STUDIO_BG_RGB, YoloWorldLeafDetector

_default_detector: YoloWorldLeafDetector | None = None


def get_leaf_detector() -> YoloWorldLeafDetector:
    global _default_detector
    if _default_detector is None:
        _default_detector = YoloWorldLeafDetector()
    return _default_detector


# ---------------------------------------------------------------------------
# M4 — Crop Consensus Voting
# ---------------------------------------------------------------------------
def _summarize_consensus_votes(results: list[dict]) -> dict:
    """Compute crop-family vote distribution and consensus status across classified leaves."""
    predictions = [r.get("prediction", {}) for r in results]
    labels = [str(p.get("label", "")) for p in predictions if p.get("label") and not p.get("error")]

    def _crop_of(label: str) -> str:
        return label.split("___")[0].strip() if "___" in label else label.split()[0]

    crops = [_crop_of(lbl) for lbl in labels]
    vote = Counter(crops)
    if not vote:
        return {
            "votes": {},
            "total_voted": 0,
            "consensus_crop": None,
            "consensus_ratio": 0.0,
            "consensus_reached": False,
            "outliers_count": 0,
            "threshold": 0.60,
        }
    top_crop, top_count = vote.most_common(1)[0]
    ratio = top_count / len(crops)
    reached = len(labels) >= 3 and ratio >= 0.60
    outliers = sum(1 for r in results if r.get("consensus_warning"))
    return {
        "votes": dict(vote),
        "total_voted": len(crops),
        "consensus_crop": top_crop if reached else None,
        "leading_crop": top_crop,
        "consensus_ratio": round(ratio, 4),
        "consensus_reached": reached,
        "outliers_count": outliers,
        "threshold": 0.60,
    }


def _apply_consensus_voting(results: list[dict]) -> list[dict]:
    """
    After classifying all leaves, detect the dominant crop type (e.g. 'Tomato')
    and flag any leaf whose predicted crop differs from the field consensus.

    A consensus is only applied when ≥ 60 % of leaves agree on the same crop
    AND at least 3 leaves were classified (not enough data → no consensus).
    """
    summary = _summarize_consensus_votes(results)
    if not summary["consensus_reached"]:
        return results

    consensus_crop = summary["consensus_crop"]
    consensus_count = summary["votes"][consensus_crop]
    total_voted = summary["total_voted"]

    def _crop_of(label: str) -> str:
        return label.split("___")[0].strip() if "___" in label else label.split()[0]

    for r in results:
        lbl = str(r.get("prediction", {}).get("label", ""))
        if not lbl or r.get("prediction", {}).get("error"):
            continue
        detected_crop = _crop_of(lbl)
        if detected_crop != consensus_crop:
            r["consensus_warning"] = (
                f"⚠ Field consensus is '{consensus_crop}' "
                f"({consensus_count}/{total_voted} leaves). "
                f"This leaf predicted '{detected_crop}' — possible misclassification."
            )
        else:
            r["consensus_crop"] = consensus_crop

    return results


def _draw_annotations(image: Image.Image, leaf_results: list[dict]) -> str:
    """Draw color-coded bounding boxes (green=healthy, red=diseased, gray=unclear) as base64 JPEG."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    for item in leaf_results:
        x1, y1, x2, y2 = item["bbox"]
        pred = item["prediction"]
        label = str(pred.get("label", ""))
        conf = float(pred.get("confidence", 0.0))

        if "Non-Plant" in label or "Unclear" in label or pred.get("error"):
            color = (148, 163, 184)
            tag = f"#{item['leaf_index']} Unclear"
        elif "healthy" in label.lower():
            color = (22, 163, 74)
            tag = f"#{item['leaf_index']} Healthy ({conf:.0%})"
        else:
            color = (220, 38, 38)
            short_disease = label.split("___")[-1].replace("_", " ")
            sev = item.get("severity") or {}
            sev_pct = sev.get("severity_pct")
            sev_tag = f" Sev:{sev_pct:.0f}%" if sev_pct is not None else ""
            out_tag = " [!OUTLIER]" if item.get("consensus_warning") else ""
            tag = f"#{item['leaf_index']} {short_disease} ({conf:.0%}{sev_tag}){out_tag}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text_y = max(2, y1 - 16)
        draw.rectangle([x1, text_y, min(annotated.width, x1 + max(90, len(tag) * 7)), text_y + 16], fill=color)
        draw.text((x1 + 3, text_y + 2), tag, fill=(255, 255, 255))

    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _is_valid_prediction(pred: dict) -> bool:
    lbl = str(pred.get("label", ""))
    return bool(lbl) and ("Non-Plant" not in lbl) and ("Unclear" not in lbl) and not pred.get("error")


def _extract_prob_map(pred: dict) -> dict[str, float]:
    probs: dict[str, float] = {}
    if _is_valid_prediction(pred):
        probs[str(pred["label"])] = float(pred.get("confidence", 0.0))
    for alt in pred.get("alternatives") or []:
        lbl = str(alt.get("label", ""))
        if lbl and lbl not in probs:
            probs[lbl] = float(alt.get("confidence", 0.0))
    return probs


def _fuse_dual_view_predictions(
    pred_solid: dict,
    pred_natural: dict | None,
    solid_weight: float = 0.60,
    natural_weight: float = 0.40,
) -> tuple[dict, dict]:
    """Combine solid-background and natural-background predictions for the same leaf.

    Finds the relation between both views (agreement, same-crop fusion, cross-crop conflict,
    or single-view rescue) and produces a unified final classification.
    """
    from ai.advisory.advisory import precautions_for

    solid_lbl = str(pred_solid.get("label", ""))
    solid_conf = round(float(pred_solid.get("confidence", 0.0)), 4)

    if not pred_natural:
        meta = {
            "relation": "solid_only",
            "agreement": True,
            "solid_label": solid_lbl,
            "solid_confidence": solid_conf,
            "natural_label": None,
            "natural_confidence": 0.0,
            "solid_weight": 1.0,
            "natural_weight": 0.0,
        }
        return pred_solid, meta

    nat_lbl = str(pred_natural.get("label", ""))
    nat_conf = round(float(pred_natural.get("confidence", 0.0)), 4)
    solid_ok = _is_valid_prediction(pred_solid)
    nat_ok = _is_valid_prediction(pred_natural)

    if not solid_ok and not nat_ok:
        relation = "both_unclear"
        final_pred = dict(pred_solid)
    elif solid_ok and not nat_ok:
        relation = "solid_only_fallback"
        final_pred = dict(pred_solid)
        final_pred["confidence"] = round(solid_conf * 0.92, 4)
    elif nat_ok and not solid_ok:
        relation = "natural_only_rescue"
        final_pred = dict(pred_natural)
        final_pred["confidence"] = round(nat_conf * 0.90, 4)
    else:
        # Both views produced valid plant predictions
        p_solid = _extract_prob_map(pred_solid)
        p_nat = _extract_prob_map(pred_natural)
        all_labels = set(p_solid) | set(p_nat)
        fused_scores = {
            lbl: solid_weight * p_solid.get(lbl, 0.0) + natural_weight * p_nat.get(lbl, 0.0)
            for lbl in all_labels
        }
        ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_lbl, best_score = ranked[0]

        if solid_lbl == nat_lbl:
            relation = "consensus_agreement"
            # Agreement between solid & natural cuts boosts confidence cleanly
            final_conf = round(min(0.99, best_score + 0.05), 4)
        else:
            crop_solid = solid_lbl.split("___")[0].strip()
            crop_nat = nat_lbl.split("___")[0].strip()
            relation = "same_crop_disease_fusion" if crop_solid == crop_nat else "cross_crop_conflict"
            final_conf = round(min(0.99, best_score), 4)

        base = pred_solid if best_lbl == solid_lbl else (pred_natural if best_lbl == nat_lbl else pred_solid)
        final_pred = dict(base)
        final_pred["label"] = best_lbl
        final_pred["confidence"] = final_conf
        final_pred["alternatives"] = [
            {"label": lbl, "confidence": round(sc, 4)}
            for lbl, sc in ranked[1:5]
        ]
        final_pred["precautions"] = precautions_for(best_lbl)

    meta = {
        "relation": relation,
        "agreement": bool(solid_ok and nat_ok and solid_lbl == nat_lbl),
        "solid_label": solid_lbl,
        "solid_confidence": solid_conf,
        "natural_label": nat_lbl,
        "natural_confidence": nat_conf,
        "solid_weight": solid_weight,
        "natural_weight": natural_weight,
    }
    return final_pred, meta


def run_multi_leaf_pipeline(
    image_bytes: bytes,
    crop_filter: str | None = None,
    max_workers: int = 4,
    max_leaves: int = 9,
    detector: YoloWorldLeafDetector | None = None,
    field_context=None,
    collect_diagnostics: bool = False,
) -> dict:
    """Detect up to 9 leaves (18 dual-view cuts: 9 solid-bg + 9 natural-bg) and fuse each pair."""
    from ai.service import _apply_prior_to_prediction, predict_leaf_disease

    t0 = time.perf_counter()
    active_detector = detector or get_leaf_detector()

    t_det_start = time.perf_counter()
    detected_leaves: list[DetectedLeaf] = active_detector.detect_and_crop(
        image_bytes,
        max_leaves=max_leaves,
        collect_diagnostics=collect_diagnostics,
        crop_filter=crop_filter,
    )
    det_ms = (time.perf_counter() - t_det_start) * 1000.0

    # Fallback: if YOLO-World finds 0 boxes, run single-image classification on the full frame
    fallback_full_frame = False
    if not detected_leaves:
        fallback_full_frame = True
        orig = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        detected_leaves = [
            DetectedLeaf(
                index=1,
                bbox=(0, 0, orig.width, orig.height),
                det_confidence=1.0,
                det_label="full_frame_fallback",
                crop_bytes=image_bytes,
            )
        ]

    solid_bg_param = (
        STUDIO_BG_RGB
        if (not fallback_full_frame and getattr(active_detector, "isolate_background", True))
        else None
    )

    def _classify_worker(leaf: DetectedLeaf) -> dict:
        t_leaf = time.perf_counter()
        pred_solid = predict_leaf_disease(
            leaf.crop_bytes,
            crop_filter=crop_filter,
            studio_bg_rgb=solid_bg_param,
        )
        pred_natural = (
            predict_leaf_disease(leaf.natural_crop_bytes, crop_filter=crop_filter)
            if leaf.natural_crop_bytes
            else None
        )
        fused_pred, dual_meta = _fuse_dual_view_predictions(pred_solid, pred_natural)
        if field_context is not None:
            fused_pred = _apply_prior_to_prediction(fused_pred, field_context, crop_filter)
        return {
            "leaf_index": leaf.index,
            "bbox": list(leaf.bbox),
            "det_confidence": leaf.det_confidence,
            "det_label": leaf.det_label,
            "anomaly_score": leaf.anomaly_score,
            "anomaly_reasons": list(leaf.anomaly_reasons),
            "elapsed_ms": round((time.perf_counter() - t_leaf) * 1000.0, 2),
            "crop_b64": base64.b64encode(leaf.crop_bytes).decode("ascii"),
            "natural_crop_b64": (
                base64.b64encode(leaf.natural_crop_bytes).decode("ascii")
                if leaf.natural_crop_bytes
                else ""
            ),
            "prediction": fused_pred,
            "dual_view": dual_meta,
            # M3: attach severity index computed during isolation
            "severity": leaf.severity or {},
        }

    t_cls_start = time.perf_counter()
    workers = min(max_workers, max(1, len(detected_leaves)))
    leaf_results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_classify_worker, leaf) for leaf in detected_leaves]
        for fut in as_completed(futures):
            leaf_results.append(fut.result())

    leaf_results.sort(key=lambda r: r["leaf_index"])
    classification_ms = (time.perf_counter() - t_cls_start) * 1000.0

    # M4: Apply field-level crop consensus voting
    t_post_start = time.perf_counter()
    leaf_results = _apply_consensus_voting(leaf_results)
    consensus_summary = _summarize_consensus_votes(leaf_results)

    healthy_count = 0
    diseased_count = 0
    unclear_count = 0
    disease_counts: dict[str, int] = {}

    # M3: Aggregate severity across the field
    severity_values: list[float] = []

    for item in leaf_results:
        lbl = str(item["prediction"].get("label", ""))
        if "Non-Plant" in lbl or "Unclear" in lbl or item["prediction"].get("error"):
            unclear_count += 1
        elif "healthy" in lbl.lower():
            healthy_count += 1
        else:
            diseased_count += 1
            disease_counts[lbl] = disease_counts.get(lbl, 0) + 1

        # Collect severity for field-level average
        sev = item.get("severity", {})
        if isinstance(sev, dict) and sev.get("severity_pct") is not None:
            severity_values.append(float(sev["severity_pct"]))

    # M3: Field-level severity summary
    field_severity: dict = {}
    if severity_values:
        avg_sev = round(sum(severity_values) / len(severity_values), 1)
        max_sev = round(max(severity_values), 1)
        if avg_sev < 15.0:
            field_grade = "Early"
        elif avg_sev < 45.0:
            field_grade = "Moderate"
        else:
            field_grade = "Severe"
        field_severity = {
            "avg_severity_pct": avg_sev,
            "max_severity_pct": max_sev,
            "field_grade": field_grade,
            "leaves_analyzed": len(severity_values),
        }

    orig_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    annotated_b64 = _draw_annotations(orig_image, leaf_results)
    post_ms = (time.perf_counter() - t_post_start) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    triage_stats = getattr(active_detector, "last_triage_stats", {
        "total_candidates_scanned": len(leaf_results),
        "selected_for_ai": len(leaf_results),
        "skipped_by_triage": 0,
    })

    relation_counts = Counter(
        (item.get("dual_view") or {}).get("relation", "solid_only")
        for item in leaf_results
    )
    total_cuts_classified = sum(
        2 if item.get("natural_crop_b64") else 1
        for item in leaf_results
    )

    env_context_summary = None
    if field_context is not None:
        env_context_summary = {
            "temperature_c": getattr(field_context, "temperature_c", None),
            "humidity_pct": getattr(field_context, "humidity_pct", None),
            "rain_last_48h": bool(getattr(field_context, "rain_last_48h", False)),
            "leaves_prior_adjusted": sum(
                1 for item in leaf_results if item["prediction"].get("env_prior_applied")
            ),
        }

    payload = {
        "pipeline_mode": "yolo_world_threaded_v2_dual_view",
        "fallback_full_frame": fallback_full_frame,
        "threads_used": workers,
        "triage": triage_stats,
        "consensus": consensus_summary,
        "field_context": env_context_summary,
        "total_leaves_detected": len(leaf_results),
        "total_cuts_classified": total_cuts_classified,
        "dual_view_relations": dict(relation_counts),
        "healthy_count": healthy_count,
        "diseased_count": diseased_count,
        "unclear_count": unclear_count,
        "disease_breakdown": disease_counts,
        # M3: field-level severity summary
        "field_severity": field_severity,
        "detection_ms": round(det_ms, 2),
        "classification_ms": round(classification_ms, 2),
        "postprocess_ms": round(post_ms, 2),
        "total_ms": round(total_ms, 2),
        "annotated_image_b64": annotated_b64,
        "leaves": leaf_results,
    }
    if collect_diagnostics:
        payload["diagnostics"] = getattr(active_detector, "last_diagnostics", {})
    return payload
