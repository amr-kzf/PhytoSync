import base64
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from app import app
from model.detection.leaf_detector import DetectedLeaf, YoloWorldLeafDetector
from model.detection import inspect_flow
from model.detection.pipeline import (
    _draw_annotations,
    _format_legend_label,
    _wrap_legend_text,
    run_detection_first_pipeline,
)


def _image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (96, 96), (70, 130, 60)).save(buffer, format="JPEG")
    return buffer.getvalue()


class MultiLeafDetectionTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_existing_disease_page_contains_single_upload_and_multi_leaf_results(self):
        response = self.client.get("/disease_detection")
        legacy_path_response = self.client.get("/disease-detection")

        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers.get("Cache-Control", ""))
        self.assertEqual(legacy_path_response.status_code, 200)
        self.assertIn("no-store", legacy_path_response.headers.get("Cache-Control", ""))
        self.assertEqual(response.data.count(b'id="leafImageInput"'), 1)
        self.assertEqual(response.data.count(b'id="uploadForm"'), 1)
        self.assertIn(b'id="multiLeafResultsContainer"', response.data)
        self.assertIn(b'id="multiLeafResultsList"', response.data)
        self.assertIn(b'id="detectionStatus"', response.data)
        self.assertIn(b"Leaves detected:", response.data)
        self.assertIn(b"hash === '#livediagnostic'", response.data)
        self.assertIn(b"payloadObj.type === 'file' || payloadObj.type === 'blob'", response.data)
        self.assertIn(b"function postMultiLeafWithFallback", response.data)
        self.assertIn(b"fetch('/api/disease/multi_leaf'", response.data)
        self.assertIn(b"fetch('/api/disease/predict'", response.data)
        self.assertNotIn(b"Analyze a whole plant", response.data)
        self.assertEqual(self.client.get("/disease_detection/multi_leaf").status_code, 404)

    def test_detector_defaults_to_project_root_yolo_weights(self):
        detector = YoloWorldLeafDetector()

        expected = Path(__file__).resolve().parents[1] / "artifacts" / "yolov8s-worldv2.pt"
        self.assertEqual(Path(detector.weights_path), expected)

    def test_flow_inspector_defaults_to_project_relative_output_directory(self):
        expected = Path(__file__).resolve().parents[1] / "artifacts" / "flow_debug"
        self.assertEqual(inspect_flow._DEFAULT_FLOW_OUTPUT_DIR, expected)

    def test_multi_leaf_api_rejects_missing_image(self):
        response = self.client.post("/api/disease/multi_leaf")

        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_multi_leaf_api_rejects_invalid_image(self):
        response = self.client.post(
            "/api/disease/multi_leaf",
            data={"file": (io.BytesIO(b"not an image"), "plant.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("error", response.get_json())

    @patch("model.detection.pipeline.run_detection_first_pipeline")
    def test_multi_leaf_api_returns_boxes_and_diagnoses(self, detect_and_classify):
        detect_and_classify.return_value = {
            "mode": "multi",
            "total_leaves_detected": 1,
            "healthy_count": 0,
            "diseased_count": 1,
            "unclear_count": 0,
            "total_ms": 24.0,
            "annotated_image_b64": "YWJj",
            "leaves": [{
                "leaf_index": 1,
                "bbox": [4, 8, 70, 72],
                "prediction": {
                    "label": "Tomato___Late_blight",
                    "confidence": 0.91,
                    "alternatives": [],
                },
            }],
        }

        response = self.client.post(
            "/api/disease/multi_leaf",
            data={"file": (io.BytesIO(_image_bytes()), "plant.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["boxes"][0]["bbox"], [4, 8, 70, 72])
        self.assertEqual(response.get_json()["boxes"][0]["diagnosis"], "Tomato___Late_blight")
        self.assertEqual(response.get_json()["leaves"][0]["diagnosis"], "Tomato___Late_blight")

    @patch("model.detection.pipeline.run_detection_first_pipeline")
    def test_multi_leaf_api_returns_existing_single_leaf_result(self, detect_and_classify):
        detect_and_classify.return_value = {
            "mode": "single",
            "detected_leaf_count": 1,
            "result": {
                "label": "Tomato___Late_blight",
                "confidence": 0.91,
                "gradcam_b64": "YWJj",
                "is_tta": True,
            },
        }

        response = self.client.post(
            "/api/disease/multi_leaf",
            data={"file": (io.BytesIO(_image_bytes()), "leaf.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["mode"], "single")
        self.assertEqual(data["result"]["label"], "Tomato___Late_blight")
        self.assertEqual(data["result"]["gradcam_b64"], "YWJj")
        self.assertTrue(data["result"]["is_tta"])

    def test_pipeline_uses_existing_single_leaf_flow_for_zero_or_one_detection(self):
        payload = _image_bytes()

        for leaves in ([], [DetectedLeaf(1, (0, 0, 48, 48), 0.9, "leaf", payload)]):
            class StubDetector:
                calls = 0

                def detect_and_crop(self, image_bytes, max_leaves):
                    self.calls += 1
                    return leaves

            detector = StubDetector()
            with patch("utils.disease_model.predict_leaf_disease", return_value={
                "label": "Tomato___healthy",
                "confidence": 0.9,
                "gradcam_b64": "cam",
                "is_tta": True,
            }) as classify:
                result = run_detection_first_pipeline(
                    payload,
                    crop_filter="tomato",
                    detector=detector,
                )

            self.assertEqual(result["mode"], "single")
            self.assertEqual(result["detected_leaf_count"], len(leaves))
            self.assertEqual(result["result"]["gradcam_b64"], "cam")
            classify.assert_called_once_with(payload, crop_filter="tomato")
            self.assertEqual(detector.calls, 1)

    def test_pipeline_classifies_multiple_leaves_with_existing_disease_service(self):
        payload = _image_bytes()
        leaves = [
            DetectedLeaf(1, (0, 0, 48, 48), 0.9, "leaf", payload),
            DetectedLeaf(2, (48, 48, 96, 96), 0.8, "leaf", payload),
        ]

        class StubDetector:
            calls = 0
            last_triage_stats = {
                "total_candidates_scanned": 2,
                "selected_for_ai": 2,
                "skipped_by_triage": 0,
            }

            def detect_and_crop(self, image_bytes, max_leaves):
                self.calls += 1
                return leaves

        detector = StubDetector()
        with patch("utils.disease_model.predict_leaf_disease", return_value={
            "label": "Tomato___healthy",
            "confidence": 0.9,
        }) as classify:
            result = run_detection_first_pipeline(payload, detector=detector)

        self.assertEqual(result["mode"], "multi")
        self.assertEqual(detector.calls, 1)
        self.assertEqual(classify.call_count, 2)
        self.assertEqual([leaf["prediction"]["label"] for leaf in result["leaves"]], [
            "Tomato___healthy",
            "Tomato___healthy",
        ])

    def test_annotation_keeps_full_predictions_in_numbered_legend(self):
        leaves = [
            {
                "leaf_index": 2,
                "bbox": [20, 10, 70, 70],
                "prediction": {
                    "label": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
                    "confidence": 0.84,
                },
            },
            {
                "leaf_index": 1,
                "bbox": [5, 5, 50, 60],
                "prediction": {"label": "Tomato___healthy", "confidence": 0.92},
            },
        ]

        self.assertEqual(
            _format_legend_label(leaves[0]),
            "#2 Corn / Cercospora leaf spot Gray leaf spot (84%)",
        )
        rendered = _draw_annotations(Image.new("RGB", (96, 96), (70, 130, 60)), leaves)
        annotated = Image.open(io.BytesIO(base64.b64decode(rendered)))

        self.assertGreater(annotated.width, 96)
        self.assertGreaterEqual(annotated.height, 96)

    def test_annotation_legend_wraps_long_labels_without_clipping(self):
        image_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        font = ImageFont.load_default()
        label = "#1 Corn / Cercospora leaf spot Gray leaf spot (84%)"

        lines = _wrap_legend_text(label, image_draw, font, max_width=90)

        self.assertGreater(len(lines), 1)
        self.assertEqual(" ".join(lines), label)
        for line in lines:
            self.assertLessEqual(image_draw.textbbox((0, 0), line, font=font)[2], 90)


if __name__ == "__main__":
    unittest.main()
