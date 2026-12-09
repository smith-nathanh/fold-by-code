import io
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit.bridge import Session
from foldkit.work_guard import control_digest


class CheckoutSubmitTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        (self.work / "fold.py").write_text("live")
        self.checkout_name = "policy-first_1"
        self.checkout = self.root / "scratch" / self.checkout_name / "work"
        self.checkout.mkdir(parents=True)
        (self.checkout / "fold.py").write_text("comparison")
        self.session = Session("a", "top_short", 0, 5, io.StringIO(),
                               practice_pool={"top_short": ["a"]},
                               work_dir=self.work, verified_snapshots=self.root / "verified")
        self.session.frame = {"frame": "ready"}

    def submit(self, token=None, **data):
        body = {"frame": "ready", "targets": [[0] * 12], **data}
        return self.session.handle("/actor/submit", body, trial_id=token)

    def bind(self, **options):
        body = {"frame": "ready", "checkout": self.checkout_name, "timeout": 60, **options}
        return self.session.handle("/actor/start_trial", body)["id"]

    def test_bound_checkout_records_only_the_running_source(self):
        token = self.bind()
        with self.assertRaisesRegex(ValueError, "active practice trial"):
            self.submit()
        with self.assertRaisesRegex(ValueError, "already running"):
            self.session.handle("/actor/reset", {})
        with self.assertRaisesRegex(ValueError, "already running"):
            self.bind()
        with self.assertRaisesRegex(ValueError, "select the checkout"):
            self.submit(token, practice_checkout="policy-other")

        self.submit(token)
        compared = control_digest({"fold.py": b"comparison"})
        self.assertEqual(self.session.episode_digest, compared)
        self.assertEqual((self.root / "verified" / compared / "fold.py").read_text(), "comparison")
        self.session.handle("/actor/end_trial", {}, trial_id=token)
        self.session.frame = {"frame": "ready"}
        with self.assertRaisesRegex(ValueError, "has ended"):
            self.submit(token)
        self.submit()
        self.assertEqual(self.session.episode_digest, control_digest({"fold.py": b"live"}))

    def test_abandoned_trial_expires_and_stale_runner_cannot_release_replacement(self):
        with patch("foldkit.bridge.monotonic", return_value=1000):
            old = self.bind()
        with patch("foldkit.bridge.monotonic", return_value=1000 + 60 + self.session.timeout):
            new = self.bind()
            self.session.handle("/actor/end_trial", {}, trial_id=old)
            with self.assertRaisesRegex(ValueError, "has ended"):
                self.submit(old)
            self.submit(new)

    def test_bind_only_accepts_current_starting_frame(self):
        with self.assertRaisesRegex(ValueError, "starting frame"):
            self.bind(frame="expired")
        self.session.steps = 1
        with self.assertRaisesRegex(ValueError, "starting frame"):
            self.bind()

    def test_bad_request_keeps_frame_and_creates_no_evidence(self):
        for name in (1, "../work", "policy-/work"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "checkout"):
                self.bind(checkout=name)
        token = self.bind()
        (self.checkout / "fold.py").unlink()
        with self.assertRaisesRegex(ValueError, "no control files"):
            self.submit(token)
        self.assertEqual(self.session.frame, {"frame": "ready"})
        self.assertFalse(self.session.pending)
        self.assertEqual(self.session.snapshot_store.load_records(), [])

    def test_symlink_at_any_checkout_component_is_rejected(self):
        token = self.bind()
        for path in (self.checkout, self.checkout.parent, self.checkout.parent.parent):
            with self.subTest(path=path):
                moved = path.with_name(path.name + "-elsewhere")
                path.rename(moved)
                path.symlink_to(moved, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "could not verify"):
                    self.submit(token)
                path.unlink()
                moved.rename(path)
        self.assertFalse(self.session.snapshot_store.load_records())

    def test_snapshot_failure_preserves_frame_and_uses_actor_privileges(self):
        self.session.work_user = "laundryactor"
        token = self.bind()
        with patch.object(self.session.snapshot_store, "record", side_effect=OSError()) as record:
            with self.assertRaisesRegex(ValueError, "could not verify"):
                self.submit(token)
            record.assert_called_once_with(self.root, episode=0, step=0, read_as_user="laundryactor",
                                           allow_empty=False, subdirs=("scratch", self.checkout_name, "work"))
        self.assertEqual(self.session.frame, {"frame": "ready"})

    def test_reader_traverses_actor_private_checkout_as_actor(self):
        self.session.work_user = "laundryactor"
        self.checkout.parent.chmod(0o700)
        run = subprocess.run

        def mock_sudo(command, **kwargs):
            self.assertEqual(command[:4], ["sudo", "-n", "-u", "laundryactor"])
            return run(command[4:], **kwargs)

        # Disallow all directory inspection in the evaluator process. Only the
        # separate actor-side read process may enter this directory.
        with patch("foldkit.work_guard.subprocess.run", side_effect=mock_sudo), \
             patch.object(Path, "is_symlink", autospec=True, side_effect=lambda path:
                          self.fail("evaluator inspected private checkout") if self.checkout.parent in path.parents
                          else False):
            self.submit(self.bind())
        self.assertEqual(self.session.episode_digest, control_digest({"fold.py": b"comparison"}))

    def test_checkouts_require_train_pool_and_work_verification(self):
        self.session.practice_pool = None
        with self.assertRaisesRegex(ValueError, "only in Train"):
            self.submit(self.bind())
        self.session.practice_pool = {"top_short": ["a"]}
        self.session.snapshot_store = None
        with self.assertRaisesRegex(ValueError, "require work verification"):
            self.submit(self.bind())


if __name__ == "__main__":
    unittest.main()
