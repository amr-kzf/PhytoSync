import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from model.detection.leaf_detector import (
    YoloWorldLeafDetector,
    _count_distinct_foliage_peaks,
    _clip_candidates_to_disjoint_boxes,
    _ensure_candidate_fallback,
    _filter_small_candidates,
    _opencv_split_leaves,
    _remove_contained_candidates,
    _split_undersegmented_candidate,
    _suppress_overlapping_candidates,
)


class LeafDetectorOversegmentationTests(unittest.TestCase):
    def test_zoomed_in_single_leaf_not_shredded(self):
        rng = np.random.default_rng(10)
        img = np.full((320, 320, 3), (220, 220, 220), dtype=np.uint8)
        leaf_tex = rng.integers(-14, 15, (320, 320, 3))
        pts = np.array(
            [[40, 160], [110, 40], [220, 50], [285, 160], [215, 275], [105, 270]],
            np.int32,
        )
        mask = np.zeros((320, 320), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        leaf_fill = np.clip(np.full((320, 320, 3), (55, 130, 48)) + leaf_tex, 0, 255).astype(np.uint8)
        img[mask > 0] = leaf_fill[mask > 0]
        cv2.line(img, (45, 160), (280, 160), (140, 175, 110), 4)
        for x in range(80, 250, 35):
            cv2.line(img, (x, 160), (x + 25, 90), (135, 170, 105), 3)
            cv2.line(img, (x, 160), (x + 25, 230), (135, 170, 105), 3)
        cv2.circle(img, (170, 120), 22, (120, 75, 45), -1)

        candidates = _opencv_split_leaves(Image.fromarray(img))

        self.assertEqual(len(candidates), 1)

    def test_zoomed_in_two_leaves_kept_intact(self):
        rng = np.random.default_rng(20)
        img = np.full((320, 400, 3), (220, 220, 220), dtype=np.uint8)
        leaf_tex = rng.integers(-14, 15, (320, 400, 3))
        pts1 = np.array(
            [[20, 160], [70, 50], [150, 60], [180, 160], [140, 265], [65, 260]],
            np.int32,
        )
        pts2 = np.array(
            [[220, 160], [265, 55], [345, 65], [385, 160], [340, 265], [260, 260]],
            np.int32,
        )
        mask = np.zeros((320, 400), dtype=np.uint8)
        cv2.fillPoly(mask, [pts1, pts2], 255)
        leaf_fill = np.clip(np.full((320, 400, 3), (58, 132, 49)) + leaf_tex, 0, 255).astype(np.uint8)
        img[mask > 0] = leaf_fill[mask > 0]
        cv2.line(img, (25, 160), (175, 160), (130, 165, 100), 3)
        cv2.line(img, (225, 160), (380, 160), (130, 165, 100), 3)

        candidates = _opencv_split_leaves(Image.fromarray(img))

        self.assertEqual(len(candidates), 2)

    def test_detector_allows_large_canopy_boxes(self):
        self.assertEqual(YoloWorldLeafDetector().max_box_ratio, 0.95)

    def test_containment_removes_inner_box(self):
        outer = (0.8, (10, 10, 90, 90), "outer", None)
        inner = (0.9, (20, 20, 50, 50), "inner", None)

        candidates = _remove_contained_candidates([outer, inner])

        self.assertEqual(candidates, [outer])

    def test_nms_keeps_higher_scoring_overlapping_box(self):
        lower = (0.6, (0, 0, 10, 10), "lower", None)
        higher = (0.9, (1, 1, 11, 11), "higher", None)

        candidates = _suppress_overlapping_candidates([lower, higher])

        self.assertEqual(candidates, [higher])

    def test_box_clipping_removes_all_remaining_intersections(self):
        candidates = [
            (0.9, (0, 0, 60, 60), "first", None),
            (0.8, (40, 20, 100, 80), "second", None),
            (0.7, (30, 50, 90, 100), "third", None),
        ]

        kept = _clip_candidates_to_disjoint_boxes(candidates)

        self.assertEqual(len(kept), 3)
        for index, (_, box, _, _) in enumerate(kept):
            for _, other, _, _ in kept[index + 1:]:
                overlap_width = max(0, min(box[2], other[2]) - max(box[0], other[0]))
                overlap_height = max(0, min(box[3], other[3]) - max(box[1], other[1]))
                self.assertEqual(overlap_width * overlap_height, 0)

    def test_minimum_area_keeps_three_largest_when_filter_would_leave_fewer(self):
        candidates = [
            (0.9, (0, 0, 20, 20), "large", None),
            (0.8, (0, 0, 15, 15), "medium", None),
            (0.7, (0, 0, 10, 10), "small", None),
            (0.6, (0, 0, 5, 5), "tiny", None),
        ]

        kept = _filter_small_candidates(candidates, img_area=10_000)

        self.assertEqual([candidate[2] for candidate in kept], ["large", "medium", "small"])

    def test_minimum_area_drops_tiny_fragment_when_fewer_than_three_inputs(self):
        candidates = [
            (0.9, (0, 0, 50, 50), "leaf", None),
            (0.8, (50, 0, 55, 20), "fragment", None),
        ]

        kept = _filter_small_candidates(candidates, img_area=10_000)

        self.assertEqual([candidate[2] for candidate in kept], ["leaf"])

    def test_undersegmentation_guard_splits_large_box_with_three_peaks(self):
        image = Image.new("RGB", (100, 100), (90, 130, 70))
        candidate = (0.8, (0, 0, 80, 80), "canopy", None)
        split_candidates = [
            (0.9, (0, 0, 30, 30), "leaf1", None),
            (0.8, (30, 0, 60, 30), "leaf2", None),
            (0.7, (60, 0, 90, 30), "leaf3", None),
        ]
        with patch(
            "model.detection.leaf_detector._count_distinct_foliage_peaks",
            return_value=3,
        ), patch(
            "model.detection.leaf_detector._opencv_split_leaves",
            return_value=split_candidates,
        ) as split:
            kept = _split_undersegmented_candidate(image, [candidate], max_leaves=12, max_box_ratio=0.95)

        self.assertEqual(kept, split_candidates)
        split.assert_called_once()

    def test_undersegmentation_guard_keeps_box_without_three_peaks(self):
        image = Image.new("RGB", (100, 100), (90, 130, 70))
        candidate = (0.8, (0, 0, 80, 80), "canopy", None)
        with patch(
            "model.detection.leaf_detector._count_distinct_foliage_peaks",
            return_value=2,
        ), patch("model.detection.leaf_detector._opencv_split_leaves") as split:
            kept = _split_undersegmented_candidate(image, [candidate], max_leaves=12, max_box_ratio=0.95)

        self.assertEqual(kept, [candidate])
        split.assert_not_called()

    def test_distance_transform_counts_separated_foliage_peaks(self):
        image = np.full((180, 260, 3), (220, 220, 220), dtype=np.uint8)
        for center in ((45, 90), (130, 90), (215, 90)):
            cv2.ellipse(image, center, (28, 55), 0, 0, 360, (55, 130, 48), -1)

        self.assertGreaterEqual(_count_distinct_foliage_peaks(Image.fromarray(image)), 3)

    def test_empty_candidates_fall_back_to_whole_image(self):
        candidates = _ensure_candidate_fallback([], img_w=120, img_h=80)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0][1], (0, 0, 120, 80))
        self.assertEqual(candidates[0][2], "full_image_fallback")


if __name__ == "__main__":
    unittest.main()
