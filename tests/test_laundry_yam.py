import importlib.util
from pathlib import Path
import unittest


@unittest.skipUnless(importlib.util.find_spec("mujoco") and
                     Path("results/yam-4310/yam_linear_4310.xml").exists(),
                     "run tasks/laundry/setup-yam.sh first")
class YamStationTest(unittest.TestCase):
    def test_rim(self):
        from tasks.laundry.yam import route, station, sweep
        for height, lift, clear in ((.12, .22, True), (.20, .22, True),
                                    (.22, .22, False), (.22, .27, True)):
            with self.subTest(height=height, lift=lift):
                count, error, hits = sweep(station(height), route(lift))
                self.assertEqual(count, 505)
                self.assertLess(error, 1e-6)
                self.assertEqual(not hits, clear)
                if not clear:
                    self.assertTrue(any("side1" in pair for pair in hits))

    def test_limits(self):
        from tasks.laundry.yam import downward, PICK, station
        model = station()
        with self.assertRaises(ValueError):
            downward(model, "L", PICK, gap=.12)
        with self.assertRaises(ValueError):
            downward(model, "R", (.25, .25, .04))

    def test_fixed_wrist(self):
        from tasks.laundry.yam_vbd import check
        for gauge in (0., .03):
            gap, mismatch = check(gauge)
            self.assertAlmostEqual(gap, gauge, delta=.0005)
            self.assertLess(mismatch, .0001)

    def test_moving_payload(self):
        from tasks.laundry.yam_motion import bench
        for close in (True, False):
            trace = bench(close)
            self.assertLess(trace[:, 1].max(), .003)
            hold = trace[(trace[:, 0] > 3.5) & (trace[:, 0] < 4)]
            if close:
                self.assertGreater(hold[:, 2].min(), .235)
                self.assertLess(abs(hold[:, 3]-.03).max(), .001)
            else:
                self.assertLess(trace[:, 2].max(), .041)
            self.assertAlmostEqual(trace[-1, 2], .04, delta=.001)
            self.assertGreater(trace[-1, 3], .094)

    def test_continuous_station_and_sensors(self):
        import numpy as np
        from tasks.laundry.yam_cloth import Episode, shirts, schedule
        start = schedule(1, True)[0][1]
        station = Episode(start, shirts(), iterations=8)
        view = station.observe()
        self.assertEqual(set(view), {"cameras", "qpos", "qvel", "command", "time"})
        overhead, left, right = view["cameras"]
        for cam in (overhead, left, right):
            self.assertEqual(cam.depth.shape, (720, 1280))
            self.assertGreater(cam.depth.max(), .1)
        self.assertAlmostEqual(overhead.points(640, 360)[2], 0., delta=1e-5)
        view["qpos"][:] = 0.
        view["command"][:] = 0.
        invalid = np.array(start)
        invalid[1, 3] = .12
        with self.assertRaises(ValueError):
            station.move(.006, invalid)
        self.assertEqual(station.arms.d.time, 0.)
        station.move(.004, start)
        station.move(.004, start)
        data = station.recording()
        np.testing.assert_allclose(data["time"], [.002, .004, .006, .008])
        self.assertGreater(data["qpos"][0, 6], .046)
        self.assertTrue(np.all(np.diff(data["xyz"][:, :, 2].mean(axis=1)) < 0))

    def test_towel_flatness_and_collision(self):
        import numpy as np
        from tasks.laundry.yam_motion import Arms, interpolate
        from tasks.laundry.yam import station
        from tasks.laundry.yam_spread import towel, sweep_edges
        from tasks.laundry.yam_score import flatness
        rest, _, xyz = towel()
        self.assertLess(flatness(rest + [.13, -.06, .005], rest)["rms_mm"], .001)
        self.assertGreater(flatness(xyz, rest)["rms_mm"], 40.)
        keys = sweep_edges()
        arms = Arms(station(), keys[0][1])
        for cmd in interpolate(keys, arms.dt):
            arms.step(cmd)
            self.assertEqual(arms.d.ncon, 0)

    def test_fold_alignment_needs_correspondence(self):
        from tasks.laundry.yam_fold import alignment
        from tasks.laundry.yam_spread import towel
        rest, _, _ = towel()
        folded = rest.copy()
        folded[:, 1] = abs(folded[:, 1])
        self.assertLess(alignment(folded)["p95_mm"], .01)
        self.assertGreater(alignment(rest)["p95_mm"], 200.)

    def test_visible_depth_pick_and_path(self):
        import numpy as np
        from tasks.laundry.yam import PARK, station
        from tasks.laundry.yam_camera import cameras
        from tasks.laundry.yam_cloth import shirts
        from tasks.laundry.yam_motion import Arms, interpolate
        from tasks.laundry.yam_policy import transfer
        m = station()
        start = np.array([[-.32, .03, .27, .095, 0.], [*PARK, .095, 0.]])
        arm = Arms(m, start)
        _, faces, xyz = next(shirts())
        views = cameras(m, arm.d, xyz, faces, [0, len(xyz)])
        moves = transfer({"cameras": views, "command": start})
        self.assertLess(abs(moves[1][1][0, 0]+.62), .012)
        for duration, end in moves:
            for cmd in interpolate([(0, start), (duration, end)], .02):
                arm.targets(cmd)
            start = end

    def test_hold_load_matches_stationary_triangle(self):
        import numpy as np
        from tasks.laundry.yam_score import balance
        rest = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        data = dict(faces=np.array([[0, 1, 2]]), rest=rest, time=np.arange(12)*.002,
                    xyz=np.repeat(rest[None], 12, axis=0), wrench=np.zeros((12, 1, 6)))
        data["wrench"][:, 0, 2] = -.981
        self.assertLess(balance(data, np.arange(2, 12), 0)["residual_weight_fraction"], 1e-6)

    def test_mixed_load_starts_clear(self):
        import numpy as np
        from tasks.laundry.yam_load import mixed
        from tasks.laundry.intersections import diagnostics
        from tasks.laundry.score import strain
        items = list(mixed(0))
        self.assertEqual(len(items), 3)
        top = .12
        for rest, faces, xyz in items:
            self.assertGreater(xyz[:, 2].min(), top)
            top = xyz[:, 2].max()
            self.assertTrue((abs(xyz[:, :2]-[-.62, -.15]) < [.17, .19]).all())
            self.assertLess(strain(xyz[None], rest, faces)["peak_p99_abs_strain"], .15)
            self.assertFalse(diagnostics(xyz[None], faces, [0, len(xyz)])["self_crossing_frames"])

    def test_shorts_have_three_openings(self):
        import numpy as np
        from tasks.laundry.scene import shorts
        rest, f = shorts()
        sides = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        edges, counts = np.unique(sides, axis=0, return_counts=True)
        self.assertEqual(counts.max(), 2)
        boundary = rest[edges[counts == 1]]
        self.assertTrue(np.allclose(abs(boundary[:, :, 1]), .10))
        neighbors = {}
        for i, j in edges[counts == 1]:
            neighbors.setdefault(i, set()).add(j)
            neighbors.setdefault(j, set()).add(i)
        self.assertTrue(all(len(adj) == 2 for adj in neighbors.values()))
        loops = []
        while neighbors:
            stack = [next(iter(neighbors))]
            count = 0
            while stack:
                vertex = stack.pop()
                if vertex in neighbors:
                    stack.extend(neighbors.pop(vertex))
                    count += 1
            loops.append(count)
        # Two five-cell legs and a twelve-cell waist, front and back
        # panels plus the end of each seam at both sides of the opening.
        self.assertEqual(sorted(loops), [12, 12, 26])

    def test_exit_wall_intersects_between_vertices(self):
        import numpy as np
        from tasks.laundry.yam_score import exit_clearance
        tri = np.array([[0, 1, 2]])
        xyz = np.array([[[-.46, -.14, .1], [-.42, -.15, .2], [-.46, -.16, .1]]])
        self.assertAlmostEqual(exit_clearance(xyz, tri), 5.)
        self.assertIsNone(exit_clearance(xyz+[.5, 0., 0.], tri))
        self.assertLess(exit_clearance(xyz-[0., 0., .01], tri), 0.)

    def test_strain_and_partial_checks(self):
        from tasks.laundry.yam_score import geometry_ok
        row = dict(geometry_stride=1, buffers_clear=True, arm_contact_steps=0,
                   inter_crossing_frames=0, self_crossing_frames=0, box_intrusion_mm=0.,
                   peak_edge_ratio=1.26, peak_p99_abs_strain=.1547)
        self.assertFalse(geometry_ok(row))
        row["peak_p99_abs_strain"] = .10
        self.assertTrue(geometry_ok(row))
        self.assertFalse(geometry_ok(dict(row, geometry_stride=10)))
