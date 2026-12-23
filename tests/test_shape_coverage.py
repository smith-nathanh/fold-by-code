"""CPU coverage regression checks without OpenUSD or simulator assets."""
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from foldkit.garment_geometry import deform_garment
from tests.test_garment_geometry import TOP


audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check-train-variants.py"))


class ShapeCoverageTest(unittest.TestCase):
    def test_paired_proportions_do_not_change_size_or_input(self):
        factors = dict(size=1.04, torso_width=.95, torso_length=1.05)
        self.assertEqual(audit["proportions"](factors, 10),
                         dict(size=1.04, torso_width=.9, torso_length=1.1))
        self.assertEqual(audit["proportions"](factors, 5), factors)
        self.assertEqual(factors["torso_width"], .95)

    def test_projection_uses_category_yaw_and_ignores_uniform_scale(self):
        p = np.array([[0, 0, 0], [0, 2, 1], [1, 0, 0], [1, 2, 1]])
        project = audit["projected"]
        self.assertAlmostEqual(project(p, .45, "top_short", 0), .5)
        self.assertAlmostEqual(project(p, .5, "pant_short", 0), 2.)
        self.assertAlmostEqual(project(p, .45, "top_short", 90), 2.)

    def test_offline_range_preserves_mesh_checks_and_live_bounds(self):
        cfg = SimpleNamespace(check_point=list(range(6)), scale=1., success_distance=[20] * 5)
        factors = audit["narrow_shirt"](.15)
        with self.assertRaisesRegex(ValueError, "variation factor"):
            deform_garment(TOP, cfg.check_point, "top_short", factors, cfg.success_distance)
        measure = audit["measure"]
        self.assertIsNotNone(measure("top_short", cfg, TOP, [[0, 1, 4]], factors, 0, 15))
        self.assertIsNone(measure("top_short", cfg, TOP, [[0, 0, 1]], factors, 0, 15))
        with self.assertRaisesRegex(ValueError, "variation factor"):
            measure("top_short", cfg, TOP, [[0, 1, 4]], {"size": 1.15}, 0, 15)

    def test_report_separates_rejections_from_narrow_ratios(self):
        summary = audit["summarize"]("top_short", [None, .88, .9, .95, 1.1])
        self.assertEqual((summary["trials"], summary["rejected"]), (5, 1))
        self.assertEqual((summary["below_095"], summary["below_090"]), (2, 1))
        self.assertEqual(summary["min"], .88)

    def test_small_sweep_reuses_draws_and_counts_all_corners(self):
        cfg = SimpleNamespace(check_point=list(range(6)), scale=1., success_distance=[20] * 5)
        pool = {"top_short": ["Top_Short_Seen_0"]}
        asset = ("top_short", pool["top_short"][0], cfg, None, TOP, [[0, 1, 4]])
        coverage = audit["coverage"]
        with patch.dict(coverage.__globals__, train_pool=lambda: pool, assets=lambda *_: [asset]):
            report = coverage(None, [], seeds=range(401, 404))
        results = report["categories"]["top_short"]
        for level in ("5%", "10%", "15%"):
            self.assertEqual(results[level]["corners"]["trials"], 32)
            self.assertEqual(results[level]["sample"]["trials"], 3)
            self.assertEqual(results[level]["matched"]["trials"], 0)
        self.assertIn(asset[1], results["coordinated_min_max"])
