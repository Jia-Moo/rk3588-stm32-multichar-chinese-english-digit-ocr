import unittest
from types import SimpleNamespace

import numpy as np

from traj_density import choose_views, insert_points, make_features
from train_traj_density import DensityBatches


class DensityTests(unittest.TestCase):
    def test_linear_insertion_preserves_corners_and_breaks(self):
        xy = np.array([[0, 0], [.5, 0], [.5, .5], [.8, .8], [.9, .8]], dtype=np.float32)
        flags = np.array([3, 1, 5, 3, 5], dtype=np.uint8)
        for profile in (1, 2):
            points, marks = insert_points(xy, flags, 768, profile, np.random.default_rng(42))
            self.assertEqual(len(points), 768)
            start, second = np.flatnonzero(marks & 2)
            self.assertEqual(start, 0)
            np.testing.assert_array_equal(points[second - 1:second + 1], xy[2:4])
            self.assertTrue(np.any(np.all(points[:second] == xy[1], axis=1)))
            self.assertTrue(np.all((points[:second, 0] == .5) | (points[:second, 1] == 0)))
            self.assertTrue(np.allclose(points[second:, 1], .8))
            features = make_features(points, marks)
            np.testing.assert_array_equal(features[1:, 2:4], np.diff(points, axis=0))
            self.assertEqual(features[-1, 7], 1)

    def test_views_repeat_for_same_seed_and_never_drop_points(self):
        lengths = np.arange(1, 769)
        first = choose_views(lengths, np.random.default_rng(42))
        second = choose_views(lengths, np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        profiles, targets = first
        np.testing.assert_array_equal(targets[profiles == 0], lengths[profiles == 0])
        self.assertTrue(np.all((lengths <= targets) & (targets <= 768)))

    def test_single_point_does_not_invent_motion(self):
        xy = np.array([[0, 0]], dtype=np.float32)
        flags = np.array([7], dtype=np.uint8)
        points, marks = insert_points(xy, flags, 768, 2, np.random.default_rng(42))
        np.testing.assert_array_equal(points, xy)
        np.testing.assert_array_equal(marks, flags)

    def test_resume_sampler_replays_the_same_remaining_views(self):
        data = SimpleNamespace(shard_ranges=[(0, 96), (96, 240)])
        lengths = np.tile(np.arange(30, 90), 4)
        sampler = DensityBatches(data, lengths, np.arange(240))
        sampler.epoch = 101
        full = list(sampler)
        self.assertEqual(sorted(item[0] for batch in full for item in batch), list(range(240)))
        sampler.offset = 3
        self.assertEqual(list(sampler), full[3:])


if __name__ == "__main__":
    unittest.main()
