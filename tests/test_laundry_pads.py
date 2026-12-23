"""Pad area, pressure, force feedback and full-rate station checks."""
from importlib.util import find_spec
import unittest
import numpy as np

physics = find_spec("newton") and find_spec("mujoco") and find_spec("newton_neural")


@unittest.skipUnless(physics, "requires the CPU laundry physics environment")
class PadTest(unittest.TestCase):
    def test_projected_area_and_centroid(self):
        from tasks.laundry.fidelity.footprint import patch, HALF
        from tasks.laundry.fidelity.fixtures import grid
        for mm in (10, 20):
            q, f = grid(mm, width=80)
            x = q[:, [0, 2, 1]].copy()
            x[:, 2] = .004-x[:, 2]
            area, moment = 0., np.zeros(3)
            for face in f:
                t = x[face]
                a, w = patch(t)
                if a:
                    self.assertAlmostEqual(sum(w), 1.)
                    self.assertGreaterEqual(min(w), -1.e-7)
                    moment += a*(w @ t)
                    area += a
                    self.assertAlmostEqual(patch(t[::-1])[0], a)
            self.assertAlmostEqual(area, 2*HALF[0]*(HALF[2]+.004), places=10)
            np.testing.assert_allclose(moment/area, [0., 0., (.004-HALF[2])/2], atol=1.e-9)
        self.assertEqual(patch(np.ones((3, 3))), (0., None))
        self.assertEqual(patch(np.zeros((3, 3))), (0., None))

    def test_compression_and_separate_clearance(self):
        from tasks.laundry.fidelity.fixtures import pad_rig, Setting
        from tasks.laundry.fidelity.footprint import HALF, COMPRESSION_M, PRESSURE_PA
        for mesh in (10, 20):
            for name, gap in (("nedo-pad", .010), ("nedo-shell", .003)):
                rig, move, start = pad_rig(Setting(name, 32, 2000, mesh), 1)
                self.assertAlmostEqual(start, gap)
                self.assertAlmostEqual(float(rig.m.particle_radius.numpy()[0]), .005)
                for closure in (0., .0003, .0006, 0.):
                    for _ in range(8):
                        move(start-closure)
                    a = 2*HALF[0]*(.004+HALF[2])
                    expected = a*PRESSURE_PA*(.5*closure/COMPRESSION_M)**2
                    f = rig.force()
                    np.testing.assert_allclose(f[:, 1], [-expected, expected], atol=.0001, rtol=.01)

    def test_substeps_cannot_change_frozen_commands(self):
        from tasks.laundry.fidelity.station import interpolate_commands
        from tasks.laundry.fidelity.review import compare
        from tasks.laundry.yam_cloth import Episode
        ref = {k:np.zeros(3) for k in Episode.fields}
        ref.update(seed=1, initial=0, faces=0, rest=0, offsets=0, time=np.arange(1, 4)/500,
                   command=np.arange(30, dtype=float).reshape(3, 2, 5))
        replay = {**ref, **{k:np.repeat(ref[k], 4, axis=0) for k in Episode.fields},
                  "time":np.arange(1, 13)/2000, "physics_hz":2000}
        replay["command"] = interpolate_commands(ref["command"], 4)
        np.testing.assert_array_equal(replay["command"][3::4], ref["command"])
        np.testing.assert_array_equal(replay["command"][5], .5*(ref["command"][0]+ref["command"][1]))
        self.assertEqual(compare(ref, replay), [])
        replay["command"][4, 0, 2] += .01
        with self.assertRaisesRegex(ValueError, "command"):
            compare(ref, replay)

    def test_full_rate_windows(self):
        from tasks.laundry.extraction.score import placement
        x = np.tile([-.62, -.15, .06], (2000, 6, 1))
        x[1400:, 3:, 0] = 0.
        w = np.zeros((2000, 2, 6))
        offsets = np.array([0, 3, 6])
        self.assertTrue(placement(x, offsets, w, 4)["released"])
        w[-399, 1, 0] = .1
        self.assertFalse(placement(x, offsets, w, 4)["released"])

    def test_substep_rim_diagnostic(self):
        from tasks.laundry.fidelity.review import diagnostics
        x = np.zeros((2000, 4, 3))
        x[1210, 0, 2] = .121
        x[-301, 2, 1] = .36
        report = {"free_hold":None}
        diagnostics(dict(physics_hz=2000, offsets=[0, 2, 4], xyz=x), report)
        self.assertAlmostEqual(report["lower_at_or_above_rim_ms"], .5)
        self.assertAlmostEqual(report["lower_max_z_mm"], 121.)
        self.assertAlmostEqual(report["xy_margin_mm"][1], -10.)

    def test_station_timing(self):
        from tasks.laundry.yam_cloth import Episode, schedule, shirts
        from pathlib import Path
        if not Path("results/yam-4310/yam_linear_4310.xml").exists():
            self.skipTest("requires YAM models")
        command = schedule(1, True)[0][1]
        e = Episode(command, shirts(), backend="nedo-pad", physics_hz=2000)
        e.move(.004, command)
        d = e.recording()
        np.testing.assert_allclose(d["time"], np.arange(1, 9)/2000)
        self.assertEqual(d["physics_hz"], 2000)
        self.assertEqual(int(e.cloth.solver.footprint.pads.sum()), 4)
