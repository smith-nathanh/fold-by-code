"""Train variation plumbing without a simulator, model, or cloud requests."""
from contextlib import redirect_stderr
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from tests import test_autoresearch

ROOT = Path(__file__).resolve().parents[1]
TRAIN = str(ROOT / "splits/train.json")


class VariationLoopTest(unittest.TestCase):
    def test_interrupted_local_round_keeps_mode_and_excludes_dev(self):
        loop = test_autoresearch.LoopTest()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = ["--harness", "codex-local", "--max-rounds", "1"]
            failed = loop.run_loop(folder, *args, "--train-variation", "shape", env={"FAKE_FATAL": "1"}, check=False)
            self.assertIn("paused before Dev", failed.stderr)
            changed = loop.run_loop(folder, *args, "--train-variation", "pose", check=False)
            self.assertIn("original --train-variation", changed.stderr)
            loop.run_loop(folder, *args)
            first, retry, dev = loop.calls(folder)
            for cmd in (first, retry):
                self.assertEqual(cmd[cmd.index("--train-variation") + 1], "shape")
            self.assertIn("--eval-suite", dev)
            self.assertNotIn("--train-variation", dev)
            state = json.loads((folder / "run/state.json").read_text())
            self.assertEqual(state["history"][0]["train"]["train_variation"], "shape")

    def test_single_category_and_invalid_manifests(self):
        loop = test_autoresearch.LoopTest()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = ["--max-rounds", "1", "--train-variation", "pose"]
            split = folder / "other.json"
            split.write_text(json.dumps({"garments": {"top_long": ["Top_Long_Seen_5"]}}))
            invalid = loop.run_loop(folder, *args, "--train-split", str(split), check=False)
            self.assertIn("invalid Train pool", invalid.stderr)
            loop.run_loop(folder, *args, "--only", "top_long")
            practice, dev = loop.calls(folder)
            self.assertEqual(practice[practice.index("--train-variation") + 1], "pose")
            self.assertNotIn("--train-variation", dev)


class VariationSubmissionTest(unittest.TestCase):
    def setUp(self):
        self.sky = MagicMock()
        spec = spec_from_file_location("submit", ROOT / "scripts/submit-practice.py")
        self.submit = module_from_spec(spec)
        with patch.dict(sys.modules, {"sky": self.sky, "dotenv": MagicMock()}):
            spec.loader.exec_module(self.submit)

    def test_reject_held_out_garments_and_evaluation(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "pool.json"
            bad.write_text(json.dumps({"garments": {"pant_long": ["Pant_Long_Unseen_0"]}}))
            for mode in ([], ["--train-split", str(bad)], ["--train-split", TRAIN, "--eval-agent"],
                         ["--train-split", TRAIN, "--seed-base", "9000"],
                         ["--train-split", TRAIN, "--eval-suite", "splits/test.json", "--eval-module", "work.fold"]):
                with self.subTest(mode=mode), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit), \
                     patch.object(sys, "argv", ["submit", "--train-variation", "shape", *mode]):
                    self.submit.main()
        self.sky.launch.assert_not_called()

    def test_stages_setting_and_refuses_missing_sources(self):
        argv = ["submit", "--train-split", TRAIN, "--harness", "codex-local", "--train-variation", "pose"]
        with patch.object(sys, "argv", argv), patch("foldkit.codex_local.preflight"), \
             patch.object(self.submit, "archive") as archive:
            def make_archive(repo, dest, args):
                with tarfile.open(dest, "w") as tar:
                    for path in (repo / "foldkit").glob("*.py"):
                        tar.add(path, arcname=f"foldkit/{path.name}")

            archive.side_effect = lambda repo, dest, args: tarfile.open(dest, "w").close()
            with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                self.submit.main()
            self.assertIn("staged HEAD is missing", errors.getvalue())
            self.sky.launch.assert_not_called()
            archive.side_effect = make_archive
            self.sky.launch.side_effect = StopIteration
            with self.assertRaises(StopIteration):
                self.submit.main()
            task = self.sky.Task.from_yaml.return_value
            self.assertEqual(task.update_envs.call_args.args[0]["LAUNDRY_TRAIN_VARIATION"], "pose")
