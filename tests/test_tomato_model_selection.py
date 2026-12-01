import io
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from model.predict import Prediction, resolve_crop_filter
from utils import disease_model


def _image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (96, 96), (70, 130, 60)).save(buffer, format="JPEG")
    return buffer.getvalue()


class TomatoModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.payload = _image_bytes()
        self.original = Mock()
        self.original.is_configured = True
        self.original.predict_bytes.return_value = Prediction(
            "Grape___Black_rot", 0.95, [{"label": "Grape___Black_rot", "confidence": 0.95}]
        )
        self.finetuned = Mock()
        self.finetuned.is_configured = True
        self.finetuned.predict_bytes.return_value = Prediction(
            "Tomato___healthy", 0.91, [{"label": "Tomato___healthy", "confidence": 0.91}]
        )
        self._previous_predictor = disease_model._finetuned_tomato_predictor
        self._previous_disabled = disease_model._finetuned_tomato_disabled
        disease_model._finetuned_tomato_predictor = None
        disease_model._finetuned_tomato_disabled = False

    def tearDown(self):
        disease_model._finetuned_tomato_predictor = self._previous_predictor
        disease_model._finetuned_tomato_disabled = self._previous_disabled

    def _active_predictor_patch(self):
        return patch(
            "utils.disease_model.get_active_predictor",
            return_value=(self.original, "public_plantvillage_baseline", "Original model active."),
        )

    def test_crop_resolution_matches_existing_predictor_filter(self):
        self.assertEqual(resolve_crop_filter("tomato"), "Tomato")
        self.assertEqual(resolve_crop_filter("grape"), "Grape")
        self.assertIsNone(resolve_crop_filter("unknown crop"))
        self.assertIsNone(resolve_crop_filter("all"))

    def test_tomato_lazily_uses_finetuned_model_under_existing_lock(self):
        def predict_under_lock(*args, **kwargs):
            self.assertTrue(disease_model._predictor_lock.locked())
            return self.finetuned.predict_bytes.return_value

        self.finetuned.predict_bytes.side_effect = predict_under_lock
        with (
            self._active_predictor_patch(),
            patch("utils.disease_model.ArtifactPredictor", return_value=self.finetuned) as factory,
            patch("utils.disease_model.analyze_image_quality", return_value=(True, [])),
        ):
            result = disease_model.predict_leaf_disease(self.payload, crop_filter="tomato")

        factory.assert_called_once_with(
            disease_model._finetuned_tomato_weights,
            disease_model._public_class_names,
            architecture="efficientnet_b0",
        )
        self.original.predict_bytes.assert_not_called()
        self.finetuned.predict_bytes.assert_called_once_with(self.payload, crop_filter="tomato")
        self.assertEqual(result["label"], "Tomato___healthy")
        self.assertEqual(result["model_mode"], "finetuned_field_tomato")

    def test_grape_and_unknown_crop_use_original_model(self):
        with (
            self._active_predictor_patch(),
            patch("utils.disease_model.ArtifactPredictor") as factory,
            patch("utils.disease_model.analyze_image_quality", return_value=(True, [])),
        ):
            grape_result = disease_model.predict_leaf_disease(self.payload, crop_filter="grape")
            unknown_result = disease_model.predict_leaf_disease(self.payload, crop_filter="mango")

        factory.assert_not_called()
        self.assertEqual(self.original.predict_bytes.call_count, 2)
        self.assertEqual(self.original.predict_bytes.call_args_list[0].kwargs["crop_filter"], "grape")
        self.assertEqual(self.original.predict_bytes.call_args_list[1].kwargs["crop_filter"], "mango")
        self.assertEqual(grape_result["model_mode"], "public_plantvillage_baseline")
        self.assertEqual(unknown_result["label"], "Grape___Black_rot")

    def test_missing_finetuned_weights_warn_once_and_fall_back(self):
        missing_weights = Path(disease_model._finetuned_tomato_weights.parent) / "missing-field-model.pt"
        with (
            self._active_predictor_patch(),
            patch("utils.disease_model._finetuned_tomato_weights", missing_weights),
            patch("utils.disease_model.ArtifactPredictor") as factory,
            patch("utils.disease_model.analyze_image_quality", return_value=(True, [])),
            self.assertLogs("utils.disease_model", level="WARNING") as captured,
        ):
            first = disease_model.predict_leaf_disease(self.payload, crop_filter="tomato")
            second = disease_model.predict_leaf_disease(self.payload, crop_filter="tomato")

        factory.assert_not_called()
        self.assertEqual(self.original.predict_bytes.call_count, 2)
        self.assertEqual(len(captured.records), 1)
        self.assertEqual(first["model_mode"], "public_plantvillage_baseline")
        self.assertEqual(second["model_mode"], "public_plantvillage_baseline")

    def test_finetuned_inference_failure_warns_once_and_falls_back(self):
        self.finetuned.predict_bytes.side_effect = RuntimeError("load failed")
        with (
            self._active_predictor_patch(),
            patch("utils.disease_model.ArtifactPredictor", return_value=self.finetuned),
            patch("utils.disease_model.analyze_image_quality", return_value=(True, [])),
            self.assertLogs("utils.disease_model", level="WARNING") as captured,
        ):
            first = disease_model.predict_leaf_disease(self.payload, crop_filter="tomato")
            second = disease_model.predict_leaf_disease(self.payload, crop_filter="tomato")

        self.assertEqual(self.finetuned.predict_bytes.call_count, 1)
        self.assertEqual(self.original.predict_bytes.call_count, 2)
        self.assertEqual(len(captured.records), 1)
        self.assertEqual(first["model_mode"], "public_plantvillage_baseline")
        self.assertEqual(second["model_mode"], "public_plantvillage_baseline")


if __name__ == "__main__":
    unittest.main()
