"""Pattern, seams and physical units of the full-size T-shirt."""
from importlib.util import find_spec
import unittest

import numpy as np

from tasks.laundry.apparel import Fabric, _panels_only, add, hinges, rigidity, tee


class ApparelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meshes = {h: tee(h) for h in (.03, .02, .015)}

    def test_closed_seams_and_four_openings(self):
        for g in self.meshes.values():
            e = np.sort(np.vstack([g.faces[:, [0, 1]], g.faces[:, [1, 2]], g.faces[:, [2, 0]]]), 1)
            edges, count = np.unique(e, axis=0, return_counts=True)
            self.assertLessEqual(count.max(), 2)
            open_ = {tuple(x) for x in edges[count == 1]}
            self.assertFalse(open_ & {tuple(sorted(x)) for x in g.seams.tolist()})
            link = {}
            for a, b in open_:
                link.setdefault(a, []).append(b)
                link.setdefault(b, []).append(a)
            self.assertTrue(all(len(v) == 2 for v in link.values()))
            loops, left = 0, set(link)
            while left:
                stack = [left.pop()]
                while stack:
                    for j in link[stack.pop()]:
                        if j in left:
                            left.remove(j)
                            stack.append(j)
                loops += 1
            self.assertEqual(loops, 4)   # hem, neck and two cuffs
            directed = np.vstack([g.faces[:, [0, 1]], g.faces[:, [1, 2]], g.faces[:, [2, 0]]])
            self.assertEqual(len(np.unique(directed, axis=0)), len(directed))

    def test_adult_size_and_weight(self):
        for h, g in self.meshes.items():
            np.testing.assert_allclose(np.ptp(g.rest, axis=0), [.92, .72, 0], atol=1e-6)
            t = g.rest[g.faces]
            area = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)/2
            self.assertTrue(.120 < area.sum()*Fabric().density < .160)
            sides = np.linalg.norm(t-np.roll(t, 1, axis=1), axis=2)
            quality = 4*np.sqrt(3)*area/(sides**2).sum(1)
            self.assertGreater(quality.min(), .3)
            self.assertLess(sides.max(), 2*h)

    def test_rigidity_has_little_direction_bias(self):
        for g in self.meshes.values():
            d = rigidity(g.rest, _panels_only(g))
            self.assertLess(d.max()/d.min(), 1.25)

    def test_repeatable(self):
        np.testing.assert_array_equal(tee(.03).points, self.meshes[.03].points)

    def test_droop_reference_matches_small_load_theory(self):
        from tasks.laundry.apparel_check import elastica
        f, length = Fabric(), .004
        theory = f.density*9.81*length**4/(8*f.bending)
        self.assertAlmostEqual(elastica(length, f)[1]/theory, 1., places=3)

    @unittest.skipUnless(find_spec("newton"), "requires Newton")
    def test_builder_offsets_flat_rest_and_soft_seams(self):
        import newton
        b, g = newton.ModelBuilder(), self.meshes[.03]
        first, second = add(b, g), add(b, g)
        self.assertEqual(second[0], len(first))
        self.assertEqual(set(b.edge_rest_angle), {0.})
        # Newton also lists open edges, which have no second face to bend against.
        paired = (np.array(b.edge_indices) >= 0).all(1)
        ke = np.array(b.edge_bending_properties)[paired, 0]
        interior = len(hinges(g.faces)[0])
        self.assertEqual((ke > 0).sum(), 2*(interior-len(g.seams)))


if __name__ == "__main__":
    unittest.main()
