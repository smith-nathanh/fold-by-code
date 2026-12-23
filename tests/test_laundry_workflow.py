"""Regression checks for persistent dual-arm laundry trials."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("newton")
                     and Path("results/yam-4310/yam_linear_4310.xml").exists(), "requires YAM setup")
class WorkflowTest(unittest.TestCase):
    def test_checkpoint_during_contact(self):
        from tasks.laundry.yam_cloth import Episode
        from tasks.laundry.yam_square import lengthwise, square
        path = square()
        live = Episode(path[0][1], [lengthwise()], 8)
        live.move(.2, path[1][1])
        saved = live.recording()
        self.assertGreater(np.abs(saved["wrench"][-1]).max(), .1)
        branch = Episode.resume(saved)
        for episode in (live, branch):
            episode.move(.04, path[1][1])
        expected, actual = live.recording(), branch.recording()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)

    def test_fold_correspondence(self):
        from tasks.laundry.yam_fold import alignment
        from tasks.laundry.yam_square import lengthwise
        grid = lengthwise()[0].copy()
        grid[:, 0] = abs(grid[:, 0])
        self.assertLess(alignment(grid, square=True)["p95_mm"], .01)
        self.assertGreater(alignment(grid)["p95_mm"], 100.)

    def test_whole_item_accounting(self):
        from tasks.laundry.yam_audit import account, location
        points = np.tile([-.62, -.15, .02], (600, 9, 1))
        points[400:, 6:] = [0., 0., .005]
        wrench = np.zeros((600, 2, 6))
        wrench[-1, 0, 1] = .1
        args = points, [0, 3, 6, 9], points[0], [400, 600], ["settle", "lift"], wrench
        first, second = account(*args)
        self.assertTrue(first["no_hand_force"])
        self.assertFalse(second["no_hand_force"])
        self.assertEqual(second["items"]["towel"]["region"], "work_surface")
        points[420, 0, 2] = .13
        self.assertEqual(location(points[:, :3]), "other")
        points[400:, 6:, 2] = .03
        self.assertEqual(location(points[400:, 6:]), "other")
        points[400:, 6:] = [.62, -.15, .01]
        self.assertEqual(location(points[400:, 6:]), "output_region")
        points[-1, -1, 0] = .43
        self.assertEqual(location(points[400:, 6:]), "other")
        with self.assertRaises(ValueError):
            account(*args[:3], [400, 599], *args[4:])

    def test_layout_observation(self):
        from tasks.laundry.yam_cloth import Episode
        from tasks.laundry.yam_policy import layout_estimate
        from tasks.laundry.yam_square import CENTER, lengthwise
        park = [[-.32, .03, .27, .095, 0.], [.35, .01, .24, .095, 0.]]
        rest, faces, xyz = lengthwise()
        view = Episode(park, [(rest, faces, xyz)], 8).observe()
        layout = layout_estimate(view)
        np.testing.assert_allclose(layout["center"], [0., CENTER], atol=.003)
        self.assertGreater(abs(layout["axes"][0, 1]), .99)
        xyz[:, 0] -= .62
        view = Episode(park, [(rest, faces, xyz)], 8).observe()
        with self.assertRaises(ValueError):
            layout_estimate(view)

    def test_footprint_and_material_correspondence(self):
        from tasks.laundry.yam_footprint import material_metrics
        from tasks.laundry.yam_load import mixed
        for rest, faces, _ in mixed(0):
            flat = material_metrics(rest, rest, faces)
            self.assertAlmostEqual(flat["area_fraction"], 1.)
            self.assertGreater(flat["half_fold_p95_mm"], 100.)
            fold = rest.copy()
            fold[:, 0] = abs(fold[:, 0])
            half = material_metrics(fold, rest, faces)
            self.assertAlmostEqual(half["area_fraction"], .5, delta=.005)
            self.assertLess(half["half_fold_p95_mm"], .01)
            ball = material_metrics(fold*.1, rest, faces)
            self.assertLess(ball["area_fraction"], .01)
            self.assertLess(ball["half_fold_p95_mm"], .01)

    def test_output_support(self):
        from tasks.laundry.yam_footprint import stack_profile
        panel = np.array([[.5, -.2, .005], [.62, -.2, .005],
                          [.62, -.1, .005], [.5, -.1, .005]])
        faces = np.array([[0, 1, 2], [2, 3, 0]])
        def measure(offset):
            return stack_profile([("base", panel, faces), ("upper", panel+offset, faces)])[-1]
        self.assertEqual(measure([0., 0., .005])["near_fraction"], 1.)
        self.assertEqual(measure([.14, 0., .005])["overlap_fraction"], 0.)
        self.assertEqual(measure([0., 0., .06])["near_fraction"], 0.)
        self.assertEqual(measure([0., 0., -.003])["inverted_fraction"], 1.)
        with self.assertRaises(ValueError):
            measure([.2, 0., 0.])

    def test_persistent_stage_chain(self):
        from tasks.laundry.yam_cloth import Episode
        from tasks.laundry.yam_load import mixed
        from tasks.laundry.yam_workflow import STAGES, run
        self.assertTrue(set("end_pull anchor skim_corner smooth center_turn fold_ready fold_near take_crease".split())
                        <= STAGES.keys())
        initial = [[-.32, .03, .27, .095, 0.], [.35, .01, .24, .095, 0.]]
        live = Episode(initial, mixed(0), 8)
        live.move(.01, initial)
        saved = dict(live.recording(), stage_ends=[5], stages=["start"], seed=0)

        def hold(view):
            self.assertEqual(set(view), {"time", "cameras", "qpos", "qvel", "command"})
            return [(.01, view["command"])]

        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            path = Path(temp)/"rolling.npz"
            branch = run(None, (hold,), saved=saved, latest=path)
            with np.load(path) as first:
                np.testing.assert_array_equal(first["stage_ends"], [5, 10])
                run(None, (hold,), saved=first, latest=path)
            with np.load(path) as second:
                np.testing.assert_array_equal(second["stage_ends"], [5, 10, 15])
            self.assertEqual(list(Path(temp).iterdir()), [path])
        live.move(.01, initial)
        self.assertEqual(branch["stage_ends"], [5, 10])
        self.assertEqual(branch["stages"], ["start", "hold"])
        for field, values in live.recording().items():
            np.testing.assert_array_equal(branch[field], values, err_msg=field)

    def test_second_transfer_preserves_previous_delivery(self):
        from tasks.laundry.yam_audit import account, transfer_account
        xyz = np.tile([-.62, -.15, .02], (600, 9, 1))
        xyz[:, 6:] = [.62, -.15, .005]
        xyz[400:, 3:6] = [0., 0., .005]
        offsets = [0, 3, 6, 9]
        faces = np.arange(9).reshape(-1, 3)
        def check():
            events = account(xyz, offsets, xyz[0], [400, 600], ["stack", "end_pull"],
                             np.zeros((600, 2, 6)))
            return transfer_account(xyz, faces, offsets, *events)
        result = check()
        self.assertEqual(result["landed"], ["shorts"])
        self.assertEqual(result["retained"], ["shirt"])
        self.assertTrue(result["separated"])
        xyz[450, 6, 0] = .39
        self.assertFalse(check()["separated"])
        self.assertEqual(check()["disturbed"], ["towel"])
        xyz[450, 6, 0] = .62
        xyz[450, 0, 2] = .14
        self.assertFalse(check()["separated"])

    def test_capsule_distance(self):
        from tasks.laundry.yam_robot_audit import _distance
        triangles = np.array([
            [[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]],
            [[-2., -2., 1.2], [2., -2., 1.2], [0., 2., 1.2]],
            [[.5, -2., -.7], [.5, 2., .7], [4., 0., 1.]],
            [[0., .3, -1.4], [1., .3, -1.4], [0., 2., -1.4]],
            [[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]],
        ])
        np.testing.assert_allclose(_distance(triangles, 1.), [0., .2, .5, .5, 0.])

    def test_actual_arm_capsule(self):
        import mujoco as mj
        from tasks.laundry.yam_robot_audit import capsule_intrusion
        from tasks.laundry.yam import station
        model = station()
        d = mj.MjData(model)
        mj.mj_forward(model, d)
        i = np.flatnonzero((model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
                           & (model.geom_contype != 0))[0]
        p = d.geom_xpos[i] + np.array([[.001, 0., 0.], [0., .001, 0.], [-.001, -.001, 0.]])
        value = capsule_intrusion(model, [d.qpos], [p], np.array([[0, 1, 2]]))
        self.assertGreaterEqual(value+.00001, model.geom_size[i, 0])

    def test_local_strain_by_stage(self):
        from tasks.laundry.yam_audit import item_strain, ITEMS
        from tasks.laundry.score import strain
        rest = np.tile([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], (3, 1))
        faces = np.arange(9).reshape(3, 3)
        xyz = np.repeat(rest[None], 600, axis=0)
        xyz[256, 7, 0] = 1.5
        xyz[-1, 1, 0] = .5
        events = [dict(end_step=n, items={item: {} for item in ITEMS}) for n in (400, 600)]
        item_strain(events, xyz, rest, faces, [0, 3, 6, 9])
        self.assertEqual(events[0]["items"]["towel"]["peak_strain_step"], 257)
        self.assertEqual(events[1]["items"]["shirt"]["peak_strain_step"], 600)
        self.assertEqual(events[1]["items"]["towel"]["peak_p99_abs_strain"], 0.)
        self.assertEqual(strain(xyz, rest, faces)["peak_edge_ratio"], 1.5)

    def test_depth_guided_plans(self):
        from tasks.laundry.yam_workflow import STAGES
        from tasks.laundry.yam_policy import fold_corners
        from tasks.laundry.yam_second import clamp_leg

        class Cloud:
            def points(self, u, v):
                x = np.linspace(-.11, .095, 100)
                y = np.linspace(-.32, .13, 140)
                a, b = np.meshgrid(x, y)
                return np.stack([a, b-.13*a, np.full_like(a, .012)], axis=-1)

        view = {"cameras": [Cloud()]}
        l, r = fold_corners(view)[1][1]
        self.assertGreater(l[1]-r[1], .02)
        self.assertLess(l[0], 0.)
        self.assertGreater(r[0], 0.)
        with self.assertRaises(ValueError):
            clamp_leg(view)
        self.assertIs(STAGES["clamp_leg"], clamp_leg)
        self.assertIn("expose_exit", STAGES)

    def test_pinches_record_both_held_and_empty_fingers(self):
        import mujoco as mj
        from tasks.laundry.yam_audit import grip_history, station
        model = station()
        d = mj.MjData(model)
        mj.mj_forward(model, d)
        n = 150
        data = dict(qpos=np.repeat(d.qpos[None], n, axis=0), time=.002*np.arange(1, n+1),
                    command=np.zeros((n, 2, 5)), wrench=np.zeros((n, model.nbody, 6)))
        data["command"][:10, :, 3] = .09
        for j, side in enumerate(("left", "right"), 14):
            data["wrench"][:, model.body("R"+side+"_pad").id, :3] = d.xaxis[j]
        events = [dict(end_step=n)]
        grip_history(events, data, model)
        left, right = events[0]["pinches"]
        self.assertEqual(left["contact_fraction"], 0.)
        self.assertEqual(right["contact_fraction"], 1.)
        self.assertAlmostEqual(right["min_opposing_N"], 1.)

    def test_delivery_can_leave_and_return_between_stages(self):
        from tasks.laundry.yam_audit import account, delivery_history
        x = np.tile([-.62, -.15, .02], (900, 9, 1))
        x[400:, 6:] = [.62, -.15, .005]
        x[650, 7, 1] = -.37
        x[700:, 3:6] = [.62, -.38, .005]
        offsets = [0, 3, 6, 9]
        events = account(x, offsets, x[0], [400, 600, 900], ["settle", "stack", "next"],
                         np.zeros((900, 2, 6)))
        result = delivery_history(events, x, offsets)
        self.assertEqual(result["towel"]["first_in_bay_step"], 600)
        self.assertEqual(result["towel"]["first_left_bay_step"], 651)
        self.assertEqual(result["towel"]["region"], "output_region")
        self.assertIsNone(result["shorts"]["first_in_bay_step"])
        self.assertAlmostEqual(result["shorts"]["table_overhang_mm"], 30.)

    def test_mixed_controller_registry(self):
        from tasks.laundry.yam_workflow import STAGES
        for name in ("draw_fold", "wide_corners", "outer_crease", "ease_panel", "fold_leg",
                     "high_stack", "sleeve_transfer", "open_collar", "brush_sleeves",
                     "seam_fold", "top_stack"):
            self.assertEqual(STAGES[name].__name__, name)

    def test_full_load_progress(self):
        from tasks.laundry.yam_workflow import FULL_LOAD, remaining_load, STAGES
        names = ["settle"]+[stage.__name__ for stage in FULL_LOAD]
        self.assertEqual(tuple(STAGES[n] for n in names[1:]), FULL_LOAD)
        for count in range(1, len(names)):
            self.assertEqual(remaining_load(dict(stages=names[:count])), FULL_LOAD[count-1:])
        for invalid in (dict(stages=[]), dict(stages=names),
                        dict(stages=["settle", "clamp_leg"]),
                        dict(stages=["settle"], legacy_branch=True),
                        dict(stages=["settle"], isolated_probe=True)):
            with self.assertRaises(ValueError):
                remaining_load(invalid)

    def test_parallel_geometry_reports_global_frames(self):
        from tasks.laundry.yam_audit import geometry_batches, station
        import mujoco as mj
        model = station()
        d = mj.MjData(model)
        q = np.repeat(d.qpos[None], 8, axis=0)
        tri = np.array([[0., 0., 1.], [.12, 0., 1.], [0., .12, 1.],
                        [.02, .02, .95], [.02, .02, 1.05], [.12, .12, 1.04]])
        x = np.repeat(tri[None], 8, axis=0)
        x[:5, 3:, 0] += .4
        args = q, x, np.arange(6).reshape(2, 3), np.array([0, 3, 6])
        serial = geometry_batches(*args, workers=1)
        self.assertEqual(serial["inter_first_crossing_frame"], 5)
        self.assertEqual(serial["inter_crossing_frames"], 3)
        self.assertEqual(geometry_batches(*args, workers=2), serial)
