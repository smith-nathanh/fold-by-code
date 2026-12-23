from pathlib import Path
import tempfile
import unittest

import numpy as np

from tasks.laundry.camera import observe
from tasks.laundry.demos import export_demo
from tasks.laundry.scene import FINGER, Station


def capture():
    time = np.arange(1171) / 300
    triangle = np.array([[-.04, -.04, .012], [.04, -.04, .012], [0., .04, .012]])
    xyz = np.tile(np.vstack([triangle, triangle + [0, 0, .01]]), (len(time), 1, 1))
    xyz[:, 3:] += (time / time[-1])[:, None, None] * np.array([Station.landing, 0, Station.table])
    jaws = np.tile([[-.05, 0, .2], [.05, 0, .2]], (len(time), 1, 1))
    jaws[:, :, 1] += time[:, None] * .01
    forces = np.zeros((len(time), 2, 2, 3))
    forces[:, 0, 0, 0] = time
    forces[:, 1, 0, 0] = time * 2
    forces[:, 1, 1, 0] = -time
    return dict(time=time, hz=300, solver="nedo", seed=1, case="drop", controller="depth", decision_step=180,
                xyz=xyz, triangles=np.array([[0, 1, 2], [3, 4, 5]]), offsets=np.array([0, 3, 6]),
                boxes=Station().boxes(), jaws=jaws, finger_half=FINGER, jaw_forces=forces)


class LaundryDemosTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "training" / "one.npz"
        self.report = dict(controlled_transfer=True, geometry_ok=True, clean_transfer=True)

    def test_observations_and_future_targets(self):
        raw = capture()
        self.assertEqual(export_demo(raw, self.report, self.path), self.path)
        with np.load(self.path, allow_pickle=False) as demo:
            self.assertEqual(demo["controller"], "depth")
            self.assertEqual(demo["schema_version"], 1)
            self.assertFalse({"xyz", "offsets", "triangles", "boxes", "jaw_forces"} & set(demo))
            np.testing.assert_allclose(demo["time_s"], np.arange(4, 40)/10)
            np.testing.assert_array_equal(demo["jaw_centers_m"], raw["jaws"][120::30])
            np.testing.assert_array_equal(demo["jaw_forces_N"], raw["jaw_forces"][120::30].sum(axis=1))
            actions = demo["target_jaw_centers_m"]
            self.assertEqual(actions.shape, (35, 30, 2, 3))
            np.testing.assert_array_equal(actions.reshape(-1, 2, 3), raw["jaws"][121:])
            np.testing.assert_array_equal(actions[:, -1], demo["jaw_centers_m"][1:])
            self.assertEqual(demo["decision_index"], 2)
            for frame, step in ((0, 120), (2, 180)):
                rgb, depth = observe(raw["xyz"][step], raw["triangles"], raw["offsets"],
                                     raw["boxes"], raw["jaws"][step], raw["finger_half"])
                np.testing.assert_array_equal(demo["basket_rgb"][frame], rgb)
                np.testing.assert_array_equal(demo["basket_depth_m"][frame], depth)
            row = np.argmin(abs(demo["table_y_m"]))
            col = np.argmin(abs(demo["table_x_m"] - Station.landing))
            z = demo["camera_z_m"] - demo["table_depth_m"][:, row, col]
            self.assertAlmostEqual(z[0], Station.table)
            self.assertAlmostEqual(z[-1], Station.table + .022)

    def test_legacy_fixed_capture(self):
        raw = capture()
        del raw["controller"], raw["decision_step"]
        export_demo(raw, self.report, self.path)
        with np.load(self.path, allow_pickle=False) as demo:
            self.assertEqual(demo["controller"], "fixed")
            self.assertNotIn("decision_index", demo)

    def test_refuse_failed_partial_and_mismatched_reports(self):
        for report in ({}, dict(self.report, error="failed"), dict(self.report, seed=2),
                       *(dict(self.report, **{key: False}) for key in self.report)):
            with self.subTest(report=report), self.assertRaises(ValueError):
                export_demo(capture(), report, self.path)
        self.assertFalse(self.path.exists())

    def test_evaluation_data_is_never_a_demonstration(self):
        for split in ("practice", "test"):
            with self.assertRaisesRegex(ValueError, "train split"):
                export_demo(dict(capture(), split=split), self.report, self.path)
            with self.assertRaisesRegex(ValueError, "train split"):
                export_demo(capture(), dict(self.report, split=split), self.path)
        self.assertFalse(self.path.exists())

    def test_bad_timing_and_nonfinite_action(self):
        with self.assertRaisesRegex(ValueError, "decision"):
            export_demo(dict(capture(), decision_step=121), self.report, self.path)
        for key in ("time", "jaws"):
            raw = capture()
            raw[key][121] = np.nan
            with self.subTest(key=key), self.assertRaises(ValueError):
                export_demo(raw, self.report, self.path)
        self.assertFalse(self.path.exists())
