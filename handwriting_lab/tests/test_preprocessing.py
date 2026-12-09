"""检查方向、笔画边界、尺寸和轨迹采样，避免模型输入与训练格式错位。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing import (digit8, digit28, limit_traj_only_points, points_from_strokes, render_multi,
                           render_single, trajectory_features, validate_strokes)
from tests.fixtures import MULTI, ONE, TEN, ZERO, line


class InputTests(unittest.TestCase):
    def test_bad_coordinates_are_rejected(self):
        for point in ({"x": -0.01, "y": 0.5}, {"x": 0.5, "y": 1.01},
                      {"x": float("nan"), "y": 0.5},
                      {"x": 0.5, "y": float("inf")},
                      {"x": "text", "y": 0.5}):
            with self.subTest(point=point), self.assertRaises(ValueError):
                validate_strokes([[point]])

    def test_unreasonably_large_input_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_strokes([[{"x": 0.5, "y": 0.5}] * 100_001])

    def test_empty_input_has_no_prediction_image(self):
        for converter in (digit8, digit28):
            with self.subTest(converter=converter.__name__), self.assertRaises(ValueError):
                converter([])
        self.assertFalse(render_single([]).any())
        self.assertFalse(render_multi([]).any())

    def test_pen_up_separates_distant_strokes(self):
        strokes = [line(0.2, 0.2, 0.3, 0.2), line(0.7, 0.8, 0.8, 0.8)]
        points = points_from_strokes(strokes)
        self.assertEqual(sum(p[2] == 0 for p in points), 2)
        image = render_single(strokes)
        self.assertEqual(int(image[64, 64]), 0, "两笔之间不能凭空连出对角线")

    def test_shapes_ranges_and_input_preservation(self):
        original = [[dict(point) for point in stroke] for stroke in ZERO]
        for converter, shape, maximum in [(digit8, (8, 8), 16),
                                           (digit28, (28, 28), 255),
                                           (render_single, (128, 128), 255),
                                           (render_multi, (256, 640), 255)]:
            result = converter(ZERO)
            self.assertEqual(result.shape, shape)
            self.assertTrue(np.isfinite(result).all())
            self.assertGreater(float(result.max()), 0)
            self.assertGreaterEqual(float(result.min()), 0)
            self.assertLessEqual(float(result.max()), maximum)
        self.assertEqual(ZERO, original)

    def test_translation_does_not_change_centered_image(self):
        # 整数比例平移避免将本应相同的画布位置差误认作新字符。
        a = [line(0.2, 0.2, 0.2, 0.7), line(0.2, 0.7, 0.5, 0.7)]
        b = [[{**p, "x": p["x"] + 0.125, "y": p["y"] + 0.125} for p in s] for s in a]
        np.testing.assert_allclose(render_single(a), render_single(b), atol=1)

    def test_28_pixel_input_is_upright_not_mirrored(self):
        # L形有左竖和下横；若出现EMNIST重复转向，则象限能量会改变。
        strokes = [line(0.25, 0.15, 0.25, 0.85), line(0.25, 0.85, 0.75, 0.85)]
        image = digit28(strokes)
        self.assertGreater(int(image[:, :14].sum()), int(image[:, 14:].sum()))
        self.assertGreater(int(image[14:].sum()), int(image[:14].sum()))

    def test_multi_keeps_character_positions(self):
        image = render_multi(MULTI)
        self.assertTrue(all(image[:, i * 640 // 3:(i + 1) * 640 // 3].max() > 0 for i in range(3)))

    def test_long_trajectory_obeys_fixed_budget_and_preserves_flags(self):
        strokes = [line(0.2, 0.2, 0.8, 0.2, 900), line(0.5, 0.2, 0.5, 0.8, 900)]
        features, mask, length = trajectory_features(strokes)
        self.assertEqual(features.shape, (768, 8))
        self.assertEqual(mask.shape, (768,))
        self.assertLessEqual(length, 768)
        self.assertEqual(int(mask.sum()), length)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(int(features[mask, 5].sum()), 2)
        self.assertEqual(int(features[mask, 6].sum()), 2)

    def test_many_dot_strokes_do_not_exceed_trajectory_budget(self):
        strokes = [[{"x": (i % 20) / 25, "y": (i // 20) / 60}] for i in range(900)]
        # 无法为每笔保留一个点时，拒绝输入优于悄悄丢弃后面的笔画。
        with self.assertRaises(ValueError):
            trajectory_features(strokes)

    def test_zero_length_segments_stay_finite(self):
        features, mask, length = trajectory_features([[{"x": 0.5, "y": 0.5}] * 1500])
        self.assertGreater(length, 0)
        self.assertTrue(np.isfinite(features).all())
        self.assertEqual(int(mask.sum()), length)

    def test_traj_only_preserves_unmodified_input_at_threshold(self):
        features, mask, length = trajectory_features([line(.2, .2, .8, .8, 96)])
        limited, limited_mask = limit_traj_only_points(features, mask, length)
        self.assertIs(limited, features)
        self.assertIs(limited_mask, mask)

    def test_traj_only_limits_long_input_and_keeps_corners_and_endpoints(self):
        bent = line(.2, .2, .2, .8, 70) + line(.2, .8, .8, .8, 70)[1:]
        strokes = [bent, [{"x": .9, "y": .2}], line(.4, .2, .4, .5, 70)]
        features, mask, length = trajectory_features(strokes)
        original = features.copy()
        limited, limited_mask = limit_traj_only_points(features, mask, length)
        self.assertEqual(int(limited_mask.sum()), 64)
        np.testing.assert_array_equal(features, original)
        for flag in (5, 6):
            np.testing.assert_array_equal(limited[limited[:, flag] == 1, :2],
                                          original[original[:, flag] == 1, :2])
        self.assertTrue(np.any(np.all(limited[limited_mask, :2] == original[69, :2], axis=1)))

    def test_traj_only_keeps_all_stroke_endpoints_when_they_exceed_target(self):
        strokes = [line(.2, i / 55, .8, i / 55, 3) for i in range(50)]
        features, mask, length = trajectory_features(strokes)
        limited, limited_mask = limit_traj_only_points(features, mask, length)
        self.assertEqual(int(limited_mask.sum()), 100)
        for flag in (5, 6):
            np.testing.assert_array_equal(limited[limited[:, flag] == 1, :2],
                                          features[features[:, flag] == 1, :2])


if __name__ == "__main__":
    unittest.main()
