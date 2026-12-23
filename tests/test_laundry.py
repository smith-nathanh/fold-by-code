from importlib.util import find_spec
import unittest

import numpy as np

from tasks.laundry.scene import FINGER, GAP, Station, garments, jaws, shirt
from tasks.laundry.score import score, stages, strain
from tasks.laundry.intersections import diagnostics


class FixtureTest(unittest.TestCase):
    def test_sewn_shirt_has_four_openings(self):
        rest, faces = shirt()
        a, b, c = rest[faces].transpose(1, 0, 2)
        self.assertTrue((np.linalg.norm(np.cross(b-a, c-a), axis=1) > 0).all())
        edges = [(i, j) for face in faces for i, j in zip(face, np.roll(face, 1))]
        directed = set(edges)
        self.assertEqual(len(directed), len(edges))
        boundary = [(i, j) for i, j in directed if (j, i) not in directed]
        links = dict(boundary)
        self.assertEqual(len(links), len(boundary))
        self.assertEqual(set(links), set(links.values()))
        loops = 0
        while links:
            start = next(iter(links))
            current = links.pop(start)
            while current != start:
                current = links.pop(current)
            loops += 1
        self.assertEqual(loops, 4)

    def test_seed_changes_placement_only(self):
        for (rest, faces, placed), (r, f, other), (_, _, repeated) in zip(
                garments(0), garments(1), garments(1), strict=True):
            np.testing.assert_array_equal(rest, r)
            np.testing.assert_array_equal(faces, f)
            np.testing.assert_array_equal(other, repeated)
            self.assertFalse(np.array_equal(placed, other))
        lower, upper = [points for _, _, points in garments()]
        self.assertLess(lower[:, 2].max(), upper[:, 2].min())
        self.assertGreater(np.ptp(upper[:, 2]), .05)
        flat = list(garments(ridge=False))[1][2]
        self.assertLess(np.ptp(flat[:, 2]), .02)

    def test_drop_starts_separate_and_without_excessive_seam_strain(self):
        for seed in range(5):
            (a, fa, x), (b, fb, y) = garments(seed, drop=True)
            self.assertGreater(x[:, 2].min(), Station.rim)
            self.assertGreater(y[:, 2].min(), x[:, 2].max())
            self.assertLess(y[:, 2].max(), jaws(0, Station(), drop=True)[0, 2] - FINGER[2])
            initial = np.vstack([x, y])[None]
            faces = np.vstack([fa, fb + len(a)])
            check = diagnostics(initial, faces, [0, len(a), len(a)+len(b)])
            self.assertEqual(check["self_max_crossings"], 0)
            self.assertLess(strain(initial, np.vstack([a, b]), faces)["peak_p99_abs_strain"], .15)

    @unittest.skipUnless(find_spec("newton_neural") and find_spec("newton"), "optional CPU sim environment")
    def test_shared_simulation_can_keep_a_third_item_on_the_work_surface(self):
        from tasks.laundry.experiment import HZ, simulate
        station = Station()
        trajectory = np.stack([jaws(t, station) for t in np.arange(12)/HZ])
        items = list(garments())
        rest, faces, xyz = items[0]
        items.append((rest, faces, xyz + np.array([station.landing, 0, station.table], np.float32)))
        for name in ("vbd", "nedo"):
            out = simulate(name, station, items, trajectory)
            self.assertEqual(out["xyz"].shape, (12, 3*len(rest), 3))
            self.assertEqual(out["jaw_forces"].shape, (12, 3, 2, 3))
            np.testing.assert_allclose(out["xyz"][0], np.vstack([item[2] for item in items]))
            self.assertTrue(np.isfinite(out["xyz"]).all())

    def test_aperture_and_rim(self):
        station = Station()
        for t in np.linspace(0, 3.9, 1171):
            left, right = jaws(t, station)
            if .98 <= t <= 2.98:
                self.assertAlmostEqual(right[0] - left[0] - 2*FINGER[0], GAP)
            for p in (left, right):
                if abs(p[0] - station.half_x) <= FINGER[0] + .016:
                    self.assertGreater(p[2]-FINGER[2], station.rim)


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(391)/100
        self.station = Station()
        self.jaws = np.stack([jaws(t, self.station) for t in self.time])
        self.xyz = np.zeros((len(self.time), 6, 3))
        self.xyz[:, :, 2] = .01
        self.xyz[:, 3:, 2] = .03
        self.xyz[160:299, 3:, 2] = .3
        self.xyz[299:, 3:] = [self.station.landing, 0, self.station.table + .009]
        self.forces = np.zeros((len(self.time), 2, 2, 3))
        self.forces[160:299, 1, :, 0] = [-.1, .1]

    def grade(self):
        return stages(self.time, self.xyz, 3, self.forces, self.jaws, FINGER, self.station)

    def test_controlled_transfer_and_one_step_slip(self):
        self.assertTrue(self.grade()["controlled_transfer"])
        self.forces[225, 1, 0] = 0
        result = self.grade()
        self.assertTrue(result["on_table"])
        self.assertFalse(result["controlled_transfer"])
        self.assertEqual(result["first_lost_contact_s"], 2.25)

    def test_sleeve_trailing_and_double_pick(self):
        self.xyz[166, 4, 2] = self.station.rim - .01
        self.assertFalse(self.grade()["controlled_transfer"])
        self.xyz[166, 4, 2] = .3
        self.xyz[185, 0, 2] = self.station.rim + .01
        self.assertFalse(self.grade()["lower_retained"])
        self.assertFalse(self.grade()["controlled_transfer"])

    def test_unsupported_or_still_attached(self):
        self.xyz[-1, 3:, 2] += .08
        self.assertFalse(self.grade()["on_table"])
        self.xyz[-1, 3:, 2] -= .08
        self.forces[-1, 1, 1, 0] = .1
        self.assertFalse(self.grade()["controlled_transfer"])

    def test_partial_capture(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            score(dict(xyz=self.xyz[:-1], time=self.time[:-1], jaw_forces=self.forces[:-1], hz=100))
