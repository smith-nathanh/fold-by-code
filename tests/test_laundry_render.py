from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image

from tasks.laundry.render import comparison, frames, render


def capture():
    # Two cloth rectangles and a pair of moving jaws. The second cloth rises.
    n = 9
    x, y = np.meshgrid(np.linspace(-.3, -.1, n), np.linspace(-.1, .1, n))
    bottom = np.column_stack((x.ravel(), y.ravel(), np.full(n*n, .004)))
    cells = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    tri = np.concatenate([cells[:, None] + face for face in ([0, 1, n], [n, n+1, 1])])
    return dict(
        time=np.array([0., .5]),
        xyz=np.array([np.vstack([bottom, bottom + shift]) for shift in ([.05, 0, .01], [.18, 0, .15])]),
        triangles=np.vstack([tri, tri + n*n]),
        offsets=np.array([0, n*n, 2*n*n]),
        jaws=np.array([[[-.17, 0, .06], [-.13, 0, .06]], [[-.04, 0, .19], [0, 0, .19]]]),
        finger_half=np.array([.01, .02, .04]),
        boxes=np.array([[0, 0, -.01, .4, .2, .01], [-.05, 0, .05, .01, .2, .05],
                        [-.2, -.2, .05, .15, .01, .05]]),
    )


def controller_pair():
    fixed, depth = capture(), capture()
    for data in (fixed, depth):
        data.update(seed=np.array(17), solver=np.array("nedo"), case=np.array("drop"),
                    rest=data["xyz"][0].copy())
    depth["controller"] = np.array("depth")
    depth["jaws"][1, :, 0] += .55
    return fixed, depth


class LaundryRenderTest(unittest.TestCase):
    def test_settling_comparison_matches_drop_before_depth_feedback(self):
        old, new = controller_pair()
        for data in (old, new):
            data.update(time=np.array([0., .6, .8]), controller="depth", hz=10, iterations=4)
            for key in ("xyz", "jaws"):
                data[key] = data[key][[0, 0, 1]]
        new.update(settle_iterations=8, settle_steps=6)
        frame = next(comparison(old, new, settling=True))
        left, right = np.hsplit(np.asarray(frame), 2)
        self.assertFalse(np.array_equal(left[:35, 20:300], right[:35, 20:300]))
        np.testing.assert_array_equal(left[36:, 3:-3], right[36:, 3:-3])
        for key, value in (("solver", "vbd"), ("controller", "fixed"), ("seed", 42),
                           ("rest", new["rest"] + 1), ("iterations", 5), ("settle_steps", 7),
                           ("settle_iterations", 4), ("xyz", new["xyz"] + 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                next(comparison(old, {**new, key: value}, settling=True))
        with self.assertRaisesRegex(ValueError, "unmatched jaws"):
            next(comparison(dict(old, controller="fixed"), dict(new, controller="fixed"), settling=True))
        new["jaws"][1] += .01
        with self.assertRaisesRegex(ValueError, "unmatched jaws"):
            next(comparison(old, new, settling=True))

    def test_recorded_motion_and_timing(self):
        a, b, c = [np.asarray(image) for image in frames(capture(), fps=4)]
        np.testing.assert_array_equal(a, b)  # halfway tie goes to first frame
        self.assertEqual(a.shape, c.shape)
        for view in (slice(100, 430), slice(470, 760)):
            self.assertGreater(np.count_nonzero(a[view] != c[view]), 1000)
        self.assertEqual(sum(1 for _ in frames(capture(), fps=4, speed=.5)), 5)

    def test_pair_requires_identical_start_and_motion(self):
        left, right = capture(), capture()
        image = next(comparison(left, right))
        self.assertEqual(image.width, 2 * next(frames(left)).width)
        right["xyz"][0, 0, 2] += .01
        with self.assertRaisesRegex(ValueError, "initial cloth"):
            next(comparison(left, right))
        right["jaws"][0, 0, 0] += .01
        with self.assertRaisesRegex(ValueError, "unmatched jaws"):
            next(comparison(left, right))

    def test_controller_pair_shares_projection_but_allows_new_actions(self):
        fixed, depth = controller_pair()
        with self.assertRaisesRegex(ValueError, "unmatched jaws"):
            next(comparison(fixed, depth))
        images = list(comparison(fixed, depth, fps=2, controllers=True))
        self.assertEqual(len(images), 2)
        left, right = np.hsplit(np.asarray(images[0]), 2)
        self.assertFalse(np.array_equal(left[:35, 20:300], right[:35, 20:300]))  # controller titles
        np.testing.assert_array_equal(left[36:63, 20:300], right[36:63, 20:300])  # solver and seed
        np.testing.assert_array_equal(left[70:, 3:-3], right[70:, 3:-3])  # same starting view
        left, right = np.hsplit(np.asarray(images[-1]), 2)
        self.assertFalse(np.array_equal(left[70:, 3:-3], right[70:, 3:-3]))

    def test_controller_pair_checks_metadata_geometry_and_initial_conditions(self):
        for field in ("solver", "case", "seed", "time", "boxes", "rest", "offsets", "finger_half",
                      "triangles", "jaws", "xyz"):
            with self.subTest(field=field):
                fixed, depth = controller_pair()
                if field in ("solver", "case"):
                    depth[field] = np.array("other")
                else:
                    depth[field].flat[0] += 1
                with self.assertRaisesRegex(ValueError, "unmatched"):
                    next(comparison(fixed, depth, controllers=True))
        del depth["seed"]
        with self.assertRaisesRegex(ValueError, "unmatched seed"):
            next(comparison(fixed, depth, controllers=True))
        with self.assertRaisesRegex(ValueError, "choose either"):
            render("source.npz", "clip.mp4", compare="other.npz", compare_controller="depth.npz")

    def test_bad_state(self):
        data = capture()
        data["xyz"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            next(frames(data))
        with self.assertRaisesRegex(ValueError, "increasing"):
            next(frames(dict(capture(), time=np.array([0, 0]))))

    @unittest.skipUnless(shutil.which("ffmpeg"), "video encoding needs ffmpeg")
    def test_encode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path / "capture.npz", **capture())
            render(path / "capture.npz", path / "clip.mp4", fps=4)
            self.assertEqual((path / "clip.mp4").read_bytes()[4:8], b"ftyp")
            render(path / "capture.npz", path / "clip.gif", fps=4)
            with Image.open(path / "clip.gif") as gif:
                self.assertGreater(gif.n_frames, 1)
            fixed, depth = controller_pair()
            np.savez(path / "fixed.npz", **fixed)
            np.savez(path / "depth.npz", **depth)
            render(path / "fixed.npz", path / "pair.mp4", fps=4, compare_controller=path / "depth.npz")
            self.assertEqual((path / "pair.mp4").read_bytes()[4:8], b"ftyp")
