import json
import unittest

import numpy as np

from tasks.laundry.intersections import box_intrusion, diagnostics


class LaundryIntersectionsTest(unittest.TestCase):
    # The first mesh lies in z=0. The second pierces it with two edges.
    floor = [[0, 0, 0], [.2, 0, 0], [0, .2, 0]]
    probe = [[.02, .03, -.05], [.02, .03, .05], [.08, .03, .05]]
    faces = [[0, 1, 2], [3, 4, 5]]

    def test_first_frame_and_peak_count(self):
        cut = np.array(self.floor + self.probe)
        clear = cut.copy()
        clear[3:, 2] += .1
        result = diagnostics([clear, cut, clear, cut], self.faces, [0, 3, 6])
        self.assertEqual(json.loads(json.dumps(result)), {
            "inter_crossing_frames": 2, "inter_max_crossings": 2, "inter_first_crossing_frame": 1,
            "self_crossing_frames": 0, "self_max_crossings": 0, "self_first_crossing_frame": None,
        })

    def test_self_intersection_and_winding(self):
        cut = np.array(self.floor + self.probe)
        for faces in (self.faces, np.array(self.faces)[:, ::-1]):
            result = diagnostics([cut], faces, [0, 6])
            self.assertEqual(result["self_max_crossings"], 2)
            self.assertEqual(result["self_first_crossing_frame"], 0)
            self.assertEqual(result["inter_crossing_frames"], 0)

    def test_unique_shared_edge_and_incident_faces(self):
        cut = self.floor + self.probe + [[-.01, .03, .05]]
        # Two facets of the second mesh share the same piercing edge.
        result = diagnostics([cut], self.faces + [[4, 3, 6]], [0, 3, 7])
        self.assertEqual(result["inter_max_crossings"], 3)
        self.assertEqual(result["self_max_crossings"], 0)

    def test_contact_and_misses_are_not_crossings(self):
        probes = [
            [[.02, .03, 0], [.02, .03, .05], [.08, .03, .05]],  # touches face
            [[.02, .03, -1e-8], [.02, .03, .05], [.08, .03, .05]],  # roundoff
            [[.02, .03, 0], [.04, .03, 0], [.08, .01, 0]],  # coplanar
            [[.02, 0, -.05], [.02, 0, .05], [.08, 0, .05]],  # through boundary
            [[.18, .15, -.05], [.18, .15, .05], [.19, .15, .05]],  # outside
        ]
        result = diagnostics([self.floor + p for p in probes], self.faces, [0, 3, 6])
        self.assertEqual(result["inter_crossing_frames"], 0)
        self.assertEqual(result["self_crossing_frames"], 0)

    def test_invalid_inputs_cannot_pass_as_clean(self):
        cut = np.array([self.floor + self.probe])
        with self.assertRaises(ValueError):
            diagnostics(cut, self.faces, [0, 2, 6])
        with self.assertRaises(ValueError):
            diagnostics(cut, self.faces, [0, 5])
        with self.assertRaises(ValueError):
            diagnostics(cut, [[0, 1, 6]], [0, 6])
        cut[0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            diagnostics(cut, self.faces, [0, 3, 6])


class BoxIntrusionTest(unittest.TestCase):
    def test_face_interior_penetrates_without_vertex_or_edge_inside(self):
        # A sheet across the full box at z=0.003, then across a moving jaw.
        face = [[-.2, -.2, .003], [.2, -.2, .003], [0, .2, .003]]
        jaws = [[[0, 0, .2], [.5, 0, 0]], [[0, 0, 0], [.5, 0, 0]]]
        depth = box_intrusion([face, face], [[0, 1, 2]], jaws, [.02, .03, .01])
        self.assertAlmostEqual(depth, .007)
        self.assertIs(type(depth), float)

    def test_oblique_face_and_individual_box_dimensions(self):
        # x+y+z=1.5 reaches (.5,.5,.5) in the unit half-extent box.
        face = [[1.5, 0, 0], [0, 1.5, 0], [0, 0, 1.5]]
        boxes = [[[5, 5, 5], [0, 0, 0]]]
        depth = box_intrusion([face], [[2, 1, 0]], boxes, [[.3, .4, .2], [1, 1, 1]])
        self.assertAlmostEqual(depth, .5)

    def test_edge_past_corner_and_touching(self):
        # Face bounds overlap the box but x+y >= 2.1 excludes every point.
        for boundary, expected in [(2.1, 0.), (2., 0.), (1.8, .1)]:
            face = [[boundary, 0, 0], [0, boundary, 0], [2, 2, 0]]
            depth = box_intrusion([face], [[0, 1, 2]], [[[0, 0, 0]]], [1, 1, 1])
            self.assertAlmostEqual(depth, expected)

    def test_wrong_frame_count_and_nonpositive_extent(self):
        face = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        with self.assertRaises(ValueError):
            box_intrusion([face, face], [[0, 1, 2]], [[[0, 0, 0]]], [1, 1, 1])
        with self.assertRaises(ValueError):
            box_intrusion([face], [[0, 1, 2]], [[[0, 0, 0]]], [0, 1, 1])
