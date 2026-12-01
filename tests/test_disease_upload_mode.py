import io
import unittest
from unittest.mock import patch

from PIL import Image

from app import app


def _image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (96, 96), (70, 130, 60)).save(buffer, format="JPEG")
    return buffer.getvalue()


class DiseaseUploadModeTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_upload_page_defaults_to_accessible_single_leaf_mode(self):
        response = self.client.get("/disease_detection")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b'<fieldset id="uploadModeFieldset"', response.data)
        self.assertIn(b'<legend class="px-1 text-sm font-bold text-gray-900">Diagnosis mode</legend>', response.data)
        self.assertIn(b'id="uploadModeSingle" name="uploadMode" value="single"', response.data)
        self.assertIn(b'id="uploadModeMultiple" name="uploadMode" value="multiple"', response.data)
        self.assertIn(b'id="uploadModeSingleHelp"', response.data)
        self.assertIn(b'id="uploadModeMultipleHelp"', response.data)
        self.assertIn(b'id="uploadModeSingleHelp"', response.data)
        self.assertIn(b'value="single"', response.data)
        self.assertIn(b'value="multiple"', response.data)
        self.assertIn(b'aria-describedby="uploadModeSingleHelp" checked', response.data)

    def test_single_leaf_upload_uses_original_predict_endpoint(self):
        response = self.client.get("/disease_detection")
        page = response.get_data(as_text=True)

        self.assertIn("async function postSingleLeafUpload", page)
        self.assertIn("fetch('/api/disease/predict'", page)
        self.assertIn("payloadObj.type === 'file' && currentUploadMode === 'single'", page)
        self.assertIn("data = await postSingleLeafUpload(", page)
        self.assertIn("renderDiseaseResult(data)", page)
        self.assertIn("Leaf count is not measured.", page)

    def test_multiple_leaf_upload_keeps_detection_flow_and_camera_routing(self):
        response = self.client.get("/disease_detection")
        page = response.get_data(as_text=True)

        self.assertIn("async function postMultiLeafWithFallback", page)
        self.assertIn("fetch('/api/disease/multi_leaf'", page)
        self.assertIn("currentUploadMode === 'single'", page)
        self.assertIn("if (payloadObj.type === 'file' || payloadObj.type === 'blob')", page)
        self.assertIn("fetch('/api/disease/esp32'", page)

    def test_switching_upload_mode_clears_previous_upload_results(self):
        response = self.client.get("/disease_detection")
        page = response.get_data(as_text=True)

        self.assertIn("function clearUploadResults()", page)
        self.assertIn("diagnosisRequestSequence++", page)
        self.assertIn("document.getElementById('multiLeafResultsList').replaceChildren()", page)
        self.assertIn("document.getElementById('multiLeafCount').textContent = ''", page)
        self.assertIn("document.getElementById('multiLeafAnnotatedImage').removeAttribute('src')", page)

    @patch("webapp.routes.disease_detection.predict_leaf_disease", return_value={
        "label": "Grape___Black_rot",
        "confidence": 0.9591,
        "alternatives": [],
        "precautions": [],
        "quality_warnings": [],
        "gradcam_b64": "baseline-cam",
        "is_tta": True,
    })
    def test_original_whole_image_endpoint_still_returns_classifier_result(self, predict):
        payload = _image_bytes()
        response = self.client.post(
            "/api/disease/predict",
            data={"file": (io.BytesIO(payload), "leaf.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(result["label"], "Grape___Black_rot")
        self.assertEqual(result["confidence"], 0.9591)
        self.assertEqual(result["gradcam_b64"], "baseline-cam")
        self.assertTrue(result["is_tta"])
        predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
