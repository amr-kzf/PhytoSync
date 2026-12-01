"""Threaded two-stage multi-leaf detection and disease classification pipeline."""

from __future__ import annotations

import base64
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw, ImageFont

from model.detection.leaf_detector import DetectedLeaf, YoloWorldLeafDetector

_default_detector: YoloWorldLeafDetector | None = None
_ANNOTATION_PANEL_WIDTH = 320
_ANNOTATION_PANEL_BACKGROUND = (248, 250, 252)
_ANNOTATION_TEXT_COLOR = (15, 23, 42)


def get_leaf_detector() -> YoloWorldLeafDetector:
    global _default_detector
    if _default_detector is None:
        _default_detector = YoloWorldLeafDetector()
    return _default_detector


def _annotation_color(prediction: dict) -> tuple[int, int, int]:
    label = str(prediction.get("label", ""))
    if "Non-Plant" in label or "Unclear" in label or prediction.get("error"):
        return (148, 163, 184)
    if "healthy" in label.lower():
        return (22, 163, 74)
    return (220, 38, 38)


def _annotation_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=16)
    except TypeError:
        for font_name in ("Arial.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(font_name, 16)
            except OSError:
                continue
        return ImageFont.load_default()


def _format_legend_label(item: dict) -> str:
    prediction = item["prediction"]
    label = str(prediction.get("label") or "Unclear")
    readable_label = label.replace("___", " / ").replace("__", " / ").replace("_", " ")
    confidence = float(prediction.get("confidence", 0.0))
    return f"#{item['leaf_index']} {readable_label} ({confidence:.0%})"


def _wrap_legend_text(
    text: str,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)
            current = ""

        for character in word:
            candidate = current + character
            if current and draw.textbbox((0, 0), candidate, font=font)[2] > max_width:
                lines.append(current)
                current = character
            else:
                current = candidate

    if current:
        lines.append(current)
    return lines


def _draw_annotations(image: Image.Image, leaf_results: list[dict]) -> str:
    """Draw numbered boxes with a separate, wrapped prediction legend."""
    original = image.convert("RGB")
    font = _annotation_font()
    text_probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    font_box = text_probe.textbbox((0, 0), "Ag", font=font)
    line_height = font_box[3] - font_box[1] + 3
    panel_padding = 12
    marker_width = 8
    legend_text_width = _ANNOTATION_PANEL_WIDTH - (panel_padding * 2) - marker_width - 8
    entries = []
    for item in leaf_results:
        color = _annotation_color(item["prediction"])
        label = _format_legend_label(item)
        lines = _wrap_legend_text(label, text_probe, font, legend_text_width)
        entries.append((item, color, lines))

    header = "Per-leaf predictions"
    header_box = text_probe.textbbox((0, 0), header, font=font)
    header_height = header_box[3] - header_box[1]
    panel_height = panel_padding + header_height + 10
    panel_height += sum((len(lines) * line_height) + 10 for _, _, lines in entries)
    canvas_height = max(original.height, panel_height + panel_padding)
    canvas = Image.new(
        "RGB",
        (original.width + _ANNOTATION_PANEL_WIDTH, canvas_height),
        _ANNOTATION_PANEL_BACKGROUND,
    )
    canvas.paste(original, (0, 0))
    draw = ImageDraw.Draw(canvas)
    panel_x = original.width
    draw.text(
        (panel_x + panel_padding, panel_padding),
        header,
        fill=_ANNOTATION_TEXT_COLOR,
        font=font,
    )
    y = panel_padding + header_height + 10

    for item, color, lines in entries:
        x1, y1, x2, y2 = item["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        number = f"#{item['leaf_index']}"
        number_box = draw.textbbox((0, 0), number, font=font)
        badge_width = number_box[2] - number_box[0] + 6
        badge_height = number_box[3] - number_box[1] + 4
        badge_x = min(max(0, int(x1)), original.width - badge_width)
        badge_y = min(max(0, int(y1)), original.height - badge_height)
        draw.rectangle(
            (badge_x, badge_y, badge_x + badge_width, badge_y + badge_height),
            fill=color,
        )
        draw.text(
            (badge_x + 3, badge_y + 2),
            number,
            fill=(255, 255, 255),
            font=font,
        )

        marker_y = y + 2
        draw.rectangle(
            (
                panel_x + panel_padding,
                marker_y,
                panel_x + panel_padding + marker_width,
                marker_y + marker_width,
            ),
            fill=color,
        )
        for line in lines:
            draw.text(
                (panel_x + panel_padding + marker_width + 8, y),
                line,
                fill=_ANNOTATION_TEXT_COLOR,
                font=font,
            )
            y += line_height
        y += 10

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_multi_leaf_pipeline(
    image_bytes: bytes,
    crop_filter: str | None = None,
    max_workers: int = 4,
    max_leaves: int = 12,
    detector: YoloWorldLeafDetector | None = None,
    detected_leaves: list[DetectedLeaf] | None = None,
    detection_ms: float | None = None,
) -> dict:
    """Detect all leaves via YOLO-World and classify each leaf concurrently in worker threads."""
    from utils.disease_model import predict_leaf_disease

    t0 = time.perf_counter()
    active_detector = detector or get_leaf_detector()

    has_pre_detected_leaves = detected_leaves is not None
    if detected_leaves is None:
        t_det_start = time.perf_counter()
        detected_leaves = active_detector.detect_and_crop(image_bytes, max_leaves=max_leaves)
        det_ms = (time.perf_counter() - t_det_start) * 1000.0
    else:
        det_ms = detection_ms or 0.0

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
    if has_pre_detected_leaves:
        total_ms += det_ms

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


def run_detection_first_pipeline(
    image_bytes: bytes,
    crop_filter: str | None = None,
    detector: YoloWorldLeafDetector | None = None,
    max_leaves: int = 12,
) -> dict:
    """Keep single-leaf behavior for zero/one detections; classify multiple detections individually."""
    active_detector = detector or get_leaf_detector()
    t_det_start = time.perf_counter()
    detected_leaves = active_detector.detect_and_crop(image_bytes, max_leaves=max_leaves)
    detection_ms = (time.perf_counter() - t_det_start) * 1000.0

    if len(detected_leaves) <= 1:
        from utils.disease_model import predict_leaf_disease

        return {
            "mode": "single",
            "detected_leaf_count": len(detected_leaves),
            "detection_ms": round(detection_ms, 2),
            "result": predict_leaf_disease(image_bytes, crop_filter=crop_filter),
        }

    result = run_multi_leaf_pipeline(
        image_bytes,
        crop_filter=crop_filter,
        max_leaves=max_leaves,
        detector=active_detector,
        detected_leaves=detected_leaves,
        detection_ms=detection_ms,
    )
    result["mode"] = "multi"
    return result
