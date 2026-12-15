import unittest

import numpy as np

from foldkit.garment_geometry import _check_faces, deform_garment, factor_names


# Landmarks are followed by two points on the sleeve opening or leg.
TOP = np.array([
    [-2, 0, 0], [2, 0, 0], [-4, 2, 0], [4, 2, 0], [-2, 6, 0], [2, 6, 0],
    [4, 2, -0.5], [4, 2, 0.5],
], dtype=float)
PANTS = np.array([
    [-2, 0, 0], [2, 0, 0], [-2, 3, 0], [2, 3, 0], [-2, 6, 0], [2, 6, 0],
    [1, 6, 0], [1, 3, 0],
], dtype=float)
INDICES = list(range(6))


class GarmentGeometryTest(unittest.TestCase):
    def test_uniform_size_and_original_unchanged(self):
        p = TOP.copy()
        limits = [20, 27, 20, 0, 19]
        for kind in ("top_short", "top_long"):
            unchanged, original = deform_garment(p, INDICES, kind, {}, limits)
            np.testing.assert_allclose(unchanged, TOP, atol=1e-12)
            self.assertEqual(original, limits)
            scaled, adjusted = deform_garment(p, INDICES, kind, {"size": 0.95}, limits)
            np.testing.assert_allclose(scaled, (TOP - TOP.mean(0)) * 0.95 + TOP.mean(0))
            np.testing.assert_allclose(adjusted, np.array(limits) * 0.95)
            self.assertEqual(adjusted[3], 0)
        np.testing.assert_array_equal(p, TOP)
        self.assertEqual(limits, [20, 27, 20, 0, 19])

    def test_top_dimensions_and_tilted_frame(self):
        factors = {"torso_width": 0.94, "torso_length": 1.04,
                   "sleeve_width": 1.05, "sleeve_length": 0.98}
        limits = [20, 27, 20, 8, 19]
        p, score = deform_garment(TOP, INDICES, "top_short", factors, limits,
                                  triangles=[[0, 1, 4], [1, 5, 4], [1, 2, 3]])
        for i, j, key in [(0, 1, "torso_width"), (0, 4, "torso_length"),
                          (0, 2, "sleeve_length"), (1, 3, "sleeve_length"),
                          (6, 7, "sleeve_width")]:
            self.assertAlmostEqual(np.linalg.norm(p[i] - p[j]),
                                   np.linalg.norm(TOP[i] - TOP[j]) * factors[key])
        rotation = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        shift = [0.3, -0.5, 0.2]
        tilted, adjusted = deform_garment(TOP @ rotation + shift, INDICES, "top_short",
                                          factors, limits)
        np.testing.assert_allclose(tilted, p @ rotation + shift)
        np.testing.assert_allclose(adjusted, score)

    def test_pants_width_taper_and_length(self):
        factors = {"waist_width": 0.95, "leg_width": 1.08, "leg_length": 1.04, "taper": 0.90}
        p, _ = deform_garment(PANTS, INDICES, "pant_long", factors, [20] * 4)
        self.assertAlmostEqual(p[1, 0] - p[0, 0], 4 * 0.95)
        self.assertAlmostEqual(p[3, 0] - p[7, 0], 1.08)
        self.assertAlmostEqual(p[5, 0] - p[6, 0], 1.08 * 0.9)
        self.assertAlmostEqual(p[5, 1] - p[1, 1], 6 * 1.04)

    def test_rest_distance_ratios_in_scorer_order(self):
        cases = {
            "top_long": (TOP, [(0, 4), (2, 3), (1, 5), (0, 1), (4, 5)]),
            "pant_long": (PANTS, [(0, 4), (0, 2), (1, 3), (1, 5)]),
            "pant_short": (PANTS, [(0, 1), (4, 5), (0, 4), (1, 5)]),
        }
        for kind, (source, pairs) in cases.items():
            limits = np.arange(20, 20 + len(pairs))
            factors = dict(zip(factor_names(kind), [1.06, 0.96, 1.03, 0.95, 1.01]))
            # Slightly asymmetric, non-planar mesh and non-contiguous landmark IDs.
            p = source.copy()
            p[4] += [0.1, 0.1, 0.25]
            result, thresholds = deform_garment(p[::-1], [7, 6, 5, 4, 3, 2], kind, factors, limits)
            q = result[::-1]
            for n, (a, b) in enumerate(pairs):
                self.assertAlmostEqual(np.linalg.norm(q[a] - q[b]) / thresholds[n],
                                       np.linalg.norm(p[a] - p[b]) / limits[n])

    def test_reject_bad_inputs(self):
        args = dict(points=TOP, check_points=INDICES, kind="top_long",
                    factors={}, success_distance=[20] * 5)
        for edit in (
            dict(factors={"size": 1.11}), dict(factors={"size": float("nan")}),
            dict(factors={"size": True}), dict(factors={"taper": 0.99}),
            dict(kind="other"), dict(check_points=[0] * 6),
            dict(check_points=[-1, 1, 2, 3, 4, 5]), dict(check_points=[0, 1, 2, 3, 4, 8]),
            dict(check_points=[0, 1, 3, 2, 4, 5]), dict(points=np.zeros_like(TOP)),
            dict(points=TOP[:, :2]), dict(points=np.full_like(TOP, np.nan)),
            dict(success_distance=[20] * 4), dict(success_distance=[1, 0, 1, 1, 1]),
            dict(success_distance=[1000, 1000, 1000, 1, 1]),
            dict(triangles=[[0, 1, 0]]), dict(triangles=[[0, 1, 8]]),
            dict(triangles=[[0, 1]]), dict(triangles=[[0, 1, -1]]),
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                deform_garment(**(args | edit))
        with self.assertRaisesRegex(ValueError, "knee or hip"):
            deform_garment(PANTS, [0, 1, 4, 5, 2, 3], "pant_short", {}, [20] * 4)
        with self.assertRaisesRegex(ValueError, "sleeve"):
            deform_garment(PANTS, INDICES, "top_long", {}, [20] * 5)

    def test_reject_flipped_or_overstretched_faces(self):
        with self.assertRaisesRegex(ValueError, "flipped"):
            _check_faces(TOP, TOP * [-1, 1, 1], [[0, 1, 4]])
        with self.assertRaisesRegex(ValueError, "distortion"):
            _check_faces(TOP, TOP * [2, 1, 1], [[0, 1, 4]])
