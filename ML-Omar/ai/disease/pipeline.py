"""Threaded two-stage multi-leaf detection and disease classification pipeline."""

from __future__ import annotations

import base64
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw

from ai.disease.leaf_detector import DetectedLeaf, YoloWorldLeafDetector

_default_detector: YoloWorldLeafDetector | None = None


def get_leaf_detector() -> YoloWorldLeafDetector:
    global _default_detector
    if _default_detector is None:
        _default_detector = YoloWorldLeafDetector()
    return _default_detector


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
            tag = f"#{item['leaf_index']} {short_disease} ({conf:.0%})"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text_y = max(2, y1 - 16)
        draw.rectangle([x1, text_y, min(annotated.width, x1 + max(90, len(tag) * 7)), text_y + 16], fill=color)
        draw.text((x1 + 3, text_y + 2), tag, fill=(255, 255, 255))

    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_multi_leaf_pipeline(
    image_bytes: bytes,
    crop_filter: str | None = None,
    max_workers: int = 4,
    max_leaves: int = 12,
    detector: YoloWorldLeafDetector | None = None,
) -> dict:
    """Detect all leaves via YOLO-World and classify each leaf concurrently in worker threads."""
    from ai.service import predict_leaf_disease

    t0 = time.perf_counter()
    active_detector = detector or get_leaf_detector()

    t_det_start = time.perf_counter()
    detected_leaves: list[DetectedLeaf] = active_detector.detect_and_crop(image_bytes, max_leaves=max_leaves)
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

    def _classify_worker(leaf: DetectedLeaf) -> dict:
        t_leaf = time.perf_counter()
        pred = predict_leaf_disease(leaf.crop_bytes, crop_filter=crop_filter)
        return {
            "leaf_index": leaf.index,
            "bbox": list(leaf.bbox),
            "det_confidence": leaf.det_confidence,
            "det_label": leaf.det_label,
            "anomaly_score": leaf.anomaly_score,
            "anomaly_reasons": list(leaf.anomaly_reasons),
            "elapsed_ms": round((time.perf_counter() - t_leaf) * 1000.0, 2),
            "crop_b64": base64.b64encode(leaf.crop_bytes).decode("ascii"),
            "prediction": pred,
        }

    workers = min(max_workers, max(1, len(detected_leaves)))
    leaf_results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_classify_worker, leaf) for leaf in detected_leaves]
        for fut in as_completed(futures):
            leaf_results.append(fut.result())

    leaf_results.sort(key=lambda r: r["leaf_index"])

    healthy_count = 0
    diseased_count = 0
    unclear_count = 0
    disease_counts: dict[str, int] = {}

    for item in leaf_results:
        lbl = str(item["prediction"].get("label", ""))
        if "Non-Plant" in lbl or "Unclear" in lbl or item["prediction"].get("error"):
            unclear_count += 1
        elif "healthy" in lbl.lower():
            healthy_count += 1
        else:
            diseased_count += 1
            disease_counts[lbl] = disease_counts.get(lbl, 0) + 1

    orig_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    annotated_b64 = _draw_annotations(orig_image, leaf_results)
    total_ms = (time.perf_counter() - t0) * 1000.0

    triage_stats = getattr(active_detector, "last_triage_stats", {
        "total_candidates_scanned": len(leaf_results),
        "selected_for_ai": len(leaf_results),
        "skipped_by_triage": 0,
    })

    return {
        "pipeline_mode": "yolo_world_threaded",
        "fallback_full_frame": fallback_full_frame,
        "threads_used": workers,
        "triage": triage_stats,
        "total_leaves_detected": len(leaf_results),
        "healthy_count": healthy_count,
        "diseased_count": diseased_count,
        "unclear_count": unclear_count,
        "disease_breakdown": disease_counts,
        "detection_ms": round(det_ms, 2),
        "total_ms": round(total_ms, 2),
        "annotated_image_b64": annotated_b64,
        "leaves": leaf_results,
    }
