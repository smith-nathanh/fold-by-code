"""CPU cloth credibility regressions, separate from extraction task success."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tasks.laundry.fidelity import eligibility


class QualificationTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(benchmark="yam-extraction-v1", split="practice", index=2, seed=1003,
                        policy_sha256="a"*64, trajectory_sha256="c"*64, demo=True,
                        success=True, controlled=True, geometry_ok=True)

    def test_history_cannot_self_certify(self):
        old = json.loads(Path("experiments/yam-extraction-v1.json").read_text())
        self.assertTrue(old["success"])
        self.assertFalse(eligibility.qualified(old))
        self.assertFalse(eligibility.current_status(old)["demo"])
        self.assertTrue(old["demo"])
        from tasks.laundry.extraction.export import verified
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"score.json").write_text(json.dumps(old))
            (folder/"demo").mkdir()
            (folder/"demo"/"00.npz").touch()
            with self.assertRaisesRegex(ValueError, "physics review"):
                verified(folder)

    def test_independent_evidence_required(self):
        digest = self.row["trajectory_sha256"]
        gates = ["force_ok", "contact_ok", "convergence_ok", "replay_ok"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"review.json"
            with patch.object(eligibility, "REVIEW", path):
                self.assertFalse(eligibility.qualified(self.row))
                record = dict(self.row, **dict.fromkeys(gates, True))
                path.write_text(json.dumps(dict(captures={digest:record})))
                self.assertTrue(eligibility.qualified(self.row))
                candidate = dict(self.row, demo=False, candidate=True)
                self.assertTrue(eligibility.current_status(candidate)["demo"])
                self.assertFalse(candidate["demo"])
                for change in [dict(split="test"), dict(index=3), dict(trajectory_sha256="e"*64),
                               dict(policy_sha256="b"*64), dict(success=False), dict(error="timeout")]:
                    self.assertFalse(eligibility.qualified(dict(self.row, **change)))
                for gate in gates:
                    path.write_text(json.dumps(dict(captures={digest:{**record, gate:False}})))
                    self.assertFalse(eligibility.qualified(self.row))


physics = find_spec("newton") and find_spec("mujoco") and find_spec("newton_neural")


@unittest.skipUnless(physics, "requires the CPU laundry physics environment")
class FidelityTest(unittest.TestCase):
    def test_area_conservation(self):
        from tasks.laundry.fidelity.anchored import contact_area, vertex_area
        from tasks.laundry.fidelity.fixtures import grid
        for mesh in (10, 20):
            points, faces = grid(mesh)
            areas = vertex_area(points, faces)
            self.assertAlmostEqual(areas.sum(), .12*.12)
            vertices = np.column_stack([np.arange(len(areas)), -np.ones((len(areas), 2), int)])
            ids = np.vstack([vertices, faces])
            keys = np.column_stack([np.zeros(len(ids), int), ids])
            weights = (ids >= 0)/np.sum(ids >= 0, axis=1)[:, None]
            both = np.vstack([keys, keys+[1, 0, 0, 0]])
            shares = contact_area(areas, both, np.vstack([weights, weights]))
            self.assertTrue((shares > 0).all())
            for group in np.split(shares, 2):
                self.assertAlmostEqual(group.sum(), areas.sum())

    def test_sample_completeness_and_schedule(self):
        from tasks.laundry.fidelity.report import read_suite, summarize
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"schedule.json").write_text('[{"test":"slide"}]')
            with self.assertRaises(FileNotFoundError):
                list(read_suite(root))
            (root/"0000.json").write_text('{"test":"pull"}')
            with self.assertRaises(ValueError):
                list(read_suite(root))
        self.assertFalse(summarize([])["valid"])

    def test_matched_comparisons_and_auxiliary_grips(self):
        from tasks.laundry.fidelity.fixtures import Setting
        from tasks.laundry.fidelity.report import sensitivity, summarize
        rows = [dict(vars(Setting(mesh_mm=mm)), protocol="slide", test="slide", ratio=.5,
                     passed=mm == 20, load_ratio=1.) for mm in (10, 20)]
        comparison, = sensitivity(rows)
        self.assertEqual(comparison["change"], "mesh_mm")
        self.assertEqual(comparison["agree"], 0)
        self.assertEqual(comparison["both_pass"], 0)
        with self.assertRaises(ValueError):
            list(sensitivity(rows + rows))
        probes = [dict(test="slide", ratio=x, passed=True, load_ratio=1.)
                  for x in (.5, .9, 1.1, 1.5)]
        probes.extend(dict(test="pinch", layers=n, hold=n != 1, compression_mm=.3,
                           force_ok=True, released=True) for n in (1, 2, 4))
        probes.append(dict(test="pinch", layers=1, hold=True, compression_mm=.6,
                           force_ok=True, released=True))
        result = summarize([dict(r, wall_s=1., sim_s=.1) for r in probes])
        self.assertTrue(result["valid"])
        self.assertFalse(result["hold_ok"])

    def test_replay_comparison(self):
        from tasks.laundry.fidelity.review import compare
        from tasks.laundry.yam_cloth import Episode
        same = dict.fromkeys((*Episode.fields, "seed", "initial", "rest", "faces", "offsets"), 1)
        self.assertEqual(compare(same, same), [])
        self.assertEqual(compare(same, dict(same, xyz=2)), ["xyz"])
        for k in ("command", "time", "seed", "initial", "rest", "faces", "offsets"):
            with self.assertRaisesRegex(ValueError, k):
                compare(same, {**same, k:2})

    def test_gravity_reference(self):
        from tasks.laundry.yam_score import balance
        xyz = np.zeros((12, 3, 3))
        rest = np.eye(3)
        wrench = np.zeros((12, 1, 6))
        wrench[:, 0, 2] = -.2*9.81*np.sqrt(3)/2
        data = dict(xyz=xyz, rest=rest, faces=np.array([[0, 1, 2]]),
                    time=np.arange(12)*.002, wrench=wrench)
        result = balance(data, np.arange(2, 12), 0)
        self.assertAlmostEqual(result["residual_weight_fraction"], 0)
        wrench[:] = 0.
        self.assertAlmostEqual(balance(data, np.arange(2, 12), 0)["residual_weight_fraction"], 1)

    def test_free_hold_separation(self):
        from tasks.laundry.fidelity.station import isolated
        faces = np.arange(6).reshape(2, 3)
        x = np.tile([-.62, -.15, .04], (2, 6, 1))
        x[:, 3:, 2] = .10  # below rim but well inside
        self.assertTrue(isolated(x, faces, 3))
        x[1, 5, 2] = .046
        self.assertFalse(isolated(x, faces, 3))
        x[1, 5] = [-.448, -.15, .20]  # triangle crossing rim boundary
        self.assertFalse(isolated(x, faces, 3))

    def test_unsupported_checkpoint(self):
        from tasks.laundry.yam_cloth import Episode
        with self.assertRaisesRegex(ValueError, "optimizer history"):
            Episode.resume(dict(backend="nedo-area"))

    def test_cpu_plate_and_release(self):
        from tasks.laundry.fidelity.fixtures import Setting, slide, pinch
        c = Setting("nedo-area", 32)
        stick = slide(c, .9)
        self.assertTrue(stick["passed"], stick)
        self.assertLess(abs(stick["load_ratio"]-1.), .05)
        sliding = slide(c, 1.5)
        self.assertAlmostEqual(sliding["expected_mm_s"], 882.9)
        self.assertTrue(sliding["passed"], sliding)
        hold = pinch(c)
        self.assertTrue(hold["hold"] and hold["force_ok"] and hold["released"], hold)

    def test_force_regulation_and_bending(self):
        from tasks.laundry.fidelity.fixtures import Setting, pinch, hinge
        regulated = pinch(Setting("nedo-area", 32), target_N=.08)
        self.assertTrue(regulated["passed"] and regulated["load_ok"], regulated)
        self.assertAlmostEqual(regulated["normal_N"], .08, delta=.008)
        for backend in ("vbd", "nedo"):
            result = hinge(Setting(backend, 128))
            self.assertTrue(result["passed"], result)

    def test_cpu_yam_optional_backend(self):
        if not Path("results/yam-4310/yam_linear_4310.xml").exists():
            self.skipTest("requires YAM models")
        from tasks.laundry.yam_cloth import Episode, schedule, shirts
        command = schedule(1, True)[0][1]
        for name in ("nedo", "nedo-area"):
            episode = Episode(command, shirts(), backend=name)
            episode.move(.004, command)
            capture = episode.recording()
            self.assertEqual(capture["backend"], name)
            self.assertTrue(np.isfinite(capture["xyz"]).all())
            self.assertTrue(episode.cloth.state.particle_q.device.is_cpu)
