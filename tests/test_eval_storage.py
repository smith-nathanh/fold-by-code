import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit import eval_suite


class EvaluationStorageTests(unittest.TestCase):
    def test_disposable_local_trial(self):
        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            for rel in ("work/logs", "work/.git", "work/fixtures", "scratch"):
                (ws / rel).mkdir(parents=True)
            (ws / "scratch/previous").touch()
            (ws / "work/fixtures/asset").write_text("frozen")
            (ws / "work/fold.py").write_text("""
from pathlib import Path
from tempfile import gettempdir
assert not Path("work/.git").exists()
assert not Path("work/logs").exists()
assert not Path("scratch/previous").exists()
for folder in [Path.home(), Path(gettempdir()), Path("scratch")]:
    (folder / "marker").touch(exist_ok=False)
asset = Path("work/fixtures/asset")
print(asset.read_text())
asset.write_text("changed")
""")
            for _ in range(2):
                rc, out, err, _ = eval_suite._run_module_cmd(
                    Path(sys.executable), ws, "work.fold", "http://127.0.0.1:1", None)
                self.assertEqual(rc, 0, err)
                self.assertEqual(out.strip(), "frozen")
            self.assertEqual((ws / "work/fixtures/asset").read_text(), "frozen")
            self.assertFalse((ws / "scratch/marker").exists())
            (ws / "work/data").symlink_to(ws / "scratch")
            with self.assertRaisesRegex(ValueError, "symbolic links"):
                eval_suite._run_module_cmd(Path(sys.executable), ws, "work.fold", "", None)

    def test_linux_launch_has_no_writable_host_mount_or_unsandboxed_fallback(self):
        actor = Path("/var/tmp/laundry-suite-fake")
        python = actor / "venv/bin/python"
        with patch.object(eval_suite.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 1, "", "mount failed")) as run:
            rc, _, _, _ = eval_suite._run_module_cmd(
                python, actor / "workspace", "work.fold", "http://127.0.0.1:8765", "laundryactor")
        self.assertEqual(rc, 1)
        run.assert_called_once()
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[-4:], [str(python), "-B", "-m", "work.fold"])
        self.assertLess(cmd.index("timeout"), cmd.index("bwrap"))
        for flag in ("--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--bind", cmd)
        self.assertNotIn("/", cmd[cmd.index("bwrap"):])
        mounts = {cmd[i+2]: cmd[i+1] for i, x in enumerate(cmd) if x == "--ro-bind"}
        self.assertEqual(mounts["/workspace"], str(actor / "workspace"))
        for folder in ("venv", "python"):
            self.assertEqual(mounts[str(actor / folder)], str(actor / folder))
        self.assertEqual({cmd[i+1] for i, x in enumerate(cmd) if x == "--tmpfs"},
                         {"/home/laundryactor", "/tmp", "/var/tmp", "/workspace/scratch"})

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bwrap"), "requires Linux bubblewrap")
    def test_bwrap_isolates_frozen_files_and_background_children(self):
        # Run as the current user, without sudo. Exercise the actual mount list.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("python", "venv/bin", "workspace/work", "workspace/scratch"):
                (root / folder).mkdir(parents=True)
            python = root / "venv/bin/python"
            python.symlink_to("/usr/bin/python3")
            (root / "host-data").touch()
            (root / "workspace/scratch/previous").touch()
            cmd = eval_suite._actor_command(python, root / "workspace", "actor", "", 5)
            script = f"""
import os, subprocess, sys
from pathlib import Path
assert not Path({str(root / "host-data")!r}).exists()
assert not Path("scratch/previous").exists()
assert os.statvfs("work").f_flag & os.ST_RDONLY
for path in ["scratch", "/home/actor", "/var/tmp", "/tmp"]:
    (Path(path) / "marker").touch(exist_ok=False)
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
"""
            for _ in range(2):
                subprocess.run([*cmd[cmd.index("bwrap"):], "-c", script],
                               capture_output=True, timeout=8, check=True)
            self.assertFalse((root / "workspace/scratch/marker").exists())

    def test_summary_and_incomplete_progress_record_actual_budget(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            suite = output / "manifest.json"
            suite.write_text(json.dumps([{"kind": "top_short", "garment": "sample"}]))
            argv = ["eval_suite", "--suite", str(suite), "--workspace", tmp,
                    "--module", "work.fold", "--actor-python", sys.executable,
                    "--output", tmp, "--budget", "600"]

            def batch(tasks, on_episode, **kw):
                self.assertEqual(json.loads((output / "suite-progress.json").read_text())["action_budget"], 600)
                record = dict(tasks[0], reason="success", steps=59)
                on_episode(record)
                return [record], False

            with patch.object(sys, "argv", argv), patch.object(eval_suite, "run_task_batch", batch), \
                    redirect_stdout(io.StringIO()):
                eval_suite.main()
            self.assertEqual(json.loads((output / "suite-summary.json").read_text())["action_budget"], 600)
