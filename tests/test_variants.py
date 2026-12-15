import base64
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from foldkit.experience import Dataset
from foldkit.variants import Transform, sample_transforms, variants


def episode(garment="a", placement="p", category="shirt"):
    # Camera faces down at a 500 mm deep table. One point is 10 mm
    # above the table, one is 100 mm above, and one has no reading.
    scene = {
        "left_base_position": [-.25, -.25, .5], "right_base_position": [.25, -.25, .5],
        "left_base_quat_wxyz": [1, 0, 0, 0], "right_base_quat_wxyz": [1, 0, 0, 0],
        "top_camera_position": [0, 0, 1], "top_camera_quat_ros_wxyz": [0, 1, 0, 0],
        "top_camera_intrinsics": [[100, 0, 1], [0, 100, 1], [0, 0, 1]],
    }
    depth = np.array([[500, 0, 500], [500, 400, 490], [500, 500, 500]], dtype=np.uint16)
    frame = {"depth": {"dtype": "uint16", "shape": list(depth.shape),
                       "base64": base64.b64encode(depth.tobytes()).decode()}}
    meta = dict(category=category, garment_id=garment, placement_id=placement, frames=[0],
                id=f"{garment}-{placement}", scene=scene)
    return SimpleNamespace(meta=meta, frame=Mock(return_value=frame))


class VariantTest(unittest.TestCase):
    def test_transform_order_and_no_mutation(self):
        xyz = np.array([[1, -2, 6], [3, 2, 8], [1, 0, 9]])
        xyz.flags.writeable = False
        result = Transform(scale=.5, scale_x=4, scale_y=.5, angle_deg=90, dx_m=.1, dy_m=.2).apply(xyz)
        np.testing.assert_allclose(result, [[2.6, -1.8, 6], [1.6, 2.2, 8], [2.1, -1.8, 9]])
        original = Transform().apply(result)
        np.testing.assert_array_equal(result, original)
        self.assertFalse(np.shares_memory(original, result))

    def test_draws_replay_and_respect_ranges(self):
        draws = sample_transforms(12, seed=4)
        self.assertEqual(draws, sample_transforms(12, seed=4))
        self.assertNotEqual(draws, sample_transforms(12, seed=5))
        self.assertTrue(any(t.scale_x != t.scale_y for t in draws))
        for t in draws:
            self.assertTrue(all(.95 <= f <= 1.05 for f in (t.scale, t.scale_x, t.scale_y)))
            self.assertLessEqual(abs(t.angle_deg), 5.)
            self.assertLessEqual(max(abs(t.dx_m), abs(t.dy_m)), .01)
        self.assertEqual(sample_transforms(1, scale=0, axis=0, angle_deg=0, shift_m=0), (Transform(),))

    def test_reuse_changes_and_read_once_per_distinct_start(self):
        a, repeat, b = episode(), episode(), episode(placement="q")
        missing = episode(placement="q")
        missing.meta["frames"] = [10]
        transforms = [Transform(), Transform(dx_m=.1)]
        rows = variants([a, repeat, missing, b], iter(transforms), stride=1)
        a.frame.assert_not_called()
        first = next(rows)
        np.testing.assert_allclose(first.xyz, [[.0049, 0, .51]])
        first.xyz[:] = 0
        self.assertEqual((first.episode_id, first.category), ("a-p", "shirt"))
        b.frame.assert_not_called()
        rest = list(rows)
        np.testing.assert_allclose(rest[0].xyz, [[.1049, 0, .51]])
        self.assertEqual([v.transform for v in [first, *rest]], transforms * 2)
        self.assertEqual([v.placement_id for v in rest], ["p", "q", "q"])
        for ep in [a, b]:
            ep.frame.assert_called_once_with(0)
        for ep in [repeat, missing]:
            ep.frame.assert_not_called()

    def test_label_independent_foreground_and_garment_split(self):
        data = Dataset([episode(), episode(placement="q"), episode("b", "r", "trousers")])
        train, held = data.split(by="garment")
        changes = sample_transforms(3)

        def select(xyz):
            self.assertEqual(xyz.shape, (8, 3))
            return xyz[xyz[:, 2] > .55]

        a, b = (list(variants(part, changes, stride=1, foreground=select)) for part in [train, held])
        self.assertFalse({v.garment_id for v in a} & {v.garment_id for v in b})
        self.assertNotEqual(a[0].category, b[0].category)
        for left, right in zip(a, b):
            np.testing.assert_array_equal(left.xyz, right.xyz)
            self.assertAlmostEqual(left.xyz[0, 2], .6)

    def test_invalid_inputs(self):
        for xyz in ([], [[1, 2]], [[1, 2, float("nan")]]):
            with self.assertRaises(ValueError):
                Transform().apply(xyz)
        for options in (dict(scale_x=0), dict(scale=-1), dict(dx_m=float("inf"))):
            with self.assertRaises(ValueError):
                Transform(**options)
        for options in (dict(axis=1), dict(scale=-1), dict(angle_deg=float("inf")), dict(shift_m=-1)):
            with self.assertRaises(ValueError):
                sample_transforms(3, **options)
        for options in (dict(stride=0), dict(foreground=lambda xyz: xyz[:0])):
            with self.assertRaises(ValueError):
                next(variants([episode()], [Transform()], **options))


if __name__ == "__main__":
    unittest.main()
