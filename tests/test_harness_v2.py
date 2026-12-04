import asyncio
import base64
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import numpy as np

from foldkit.bridge import Session
from foldkit.png import write_png
from foldkit.harnesses import (
    api_key_env_name,
    parse_claude_code_output,
    parse_codex_output,
    parse_gemini_cli_output,
    run_harness,
)
from foldkit.video import encode_episode_frames
from foldkit.work_guard import SnapshotStore, is_control_file


def _init_git_repo(work_dir: Path) -> None:
    subprocess.run(["git", "-C", str(work_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(work_dir), "config", "user.name", "test"], check=True)
    subprocess.run(["git", "-C", str(work_dir), "config", "user.email", "t@local"], check=True)


def _git_commit(work_dir: Path, msg: str) -> None:
    subprocess.run(["git", "-C", str(work_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(work_dir), "commit", "-q", "-m", msg], check=True)


class WorkGuardTest(unittest.TestCase):
    def test_is_control_file_excludes_tests_and_non_python(self):
        self.assertTrue(is_control_file(Path("fold.py")))
        self.assertTrue(is_control_file(Path("skills/grasp.py")))
        self.assertFalse(is_control_file(Path("test_offline.py")))
        self.assertFalse(is_control_file(Path("fold_test.py")))
        self.assertFalse(is_control_file(Path("tests/test_fold.py")))
        self.assertFalse(is_control_file(Path("STATE.md")))
        self.assertFalse(is_control_file(Path("fixtures/a.npz")))

    def test_enforce_allows_verified_or_rollback_and_reverts_untested_edits(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            work = root / "work"
            work.mkdir()
            _init_git_repo(work)
            store = SnapshotStore(root / "verified-work")

            # Episode 0 tested v1
            (work / "__init__.py").write_text("")
            (work / "fold.py").write_text("VERSION = 1\n")
            (work / "STATE.md").write_text("# Lab notes\n- tried v1\n")
            _git_commit(work, "v1")
            d1 = store.record(work, episode=0, step=0)
            self.assertIsNotNone(d1)

            # Episode 1 tested v2
            (work / "fold.py").write_text("VERSION = 2\n")
            _git_commit(work, "v2")
            d2 = store.record(work, episode=1, step=0)
            self.assertNotEqual(d1, d2)

            # Clean rollback to v1 (which ran in episode 0) must be ACCEPTED!
            (work / "fold.py").write_text("VERSION = 1\n")
            res_rollback = store.enforce(work, commit=False)
            self.assertEqual(res_rollback["status"], "verified")
            self.assertFalse(res_rollback["reverted"])

            # Untested post-episode edit (v3 + new untested module) + valid docs/test additions
            (work / "fold.py").write_text("VERSION = 3  # blind guess\n")
            (work / "untested_helper.py").write_text("X = 999\n")
            (work / "STATE.md").write_text("# Lab notes\n- tried v1, v2\n- dead end: X\n")
            (work / "test_offline.py").write_text("assert True\n")
            _git_commit(work, "blind post-episode guess")

            res = store.enforce(work, commit=True)
            self.assertEqual(res["status"], "reverted_untested")
            self.assertTrue(res["reverted"])
            self.assertTrue(res["committed"])
            self.assertEqual(res["restored_episode"], 1)
            # Control code restored to latest verified snapshot (v2); untested file deleted
            self.assertEqual((work / "fold.py").read_text(), "VERSION = 2\n")
            self.assertFalse((work / "untested_helper.py").exists())
            # STATE.md and test_offline.py preserved untouched!
            self.assertIn("dead end: X", (work / "STATE.md").read_text())
            self.assertEqual((work / "test_offline.py").read_text(), "assert True\n")

    def test_bridge_submit_records_verified_work_snapshot(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            work = root / "work"
            work.mkdir()
            (work / "fold.py").write_text("def run(): return 1\n")
            store_dir = root / "verified-work"
            log = io.StringIO()
            session = Session(
                "Pant_Short_Seen_0", "pant_short", 0, 2, log, timeout=3,
                work_dir=work, verified_snapshots=store_dir,
            )
            pixel = {"base64": "AP8A", "dtype": "uint8", "shape": [1, 1, 3]}
            obs_payload = {
                "observation.state": [0.0] * 12,
                "check_status": [False],
                **{f"observation.images.{k}_rgb": pixel for k in ("top", "left", "right")},
            }

            def sim():
                session.handle("/next_task", {})
                session.handle("/reset", {})
                while not session.handle("/infer", obs_payload).get("stop"):
                    pass

            t = Thread(target=sim)
            t.start()
            obs = session.handle("/actor/observe", {})
            session.handle("/actor/submit", {"frame": obs["frame"], "targets": [[0.0] * 12]})
            with session.changed:
                session.finish("done")
            t.join(3)

            records = SnapshotStore(store_dir).load_records()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["episode"], 0)
            self.assertIn("work_verified", log.getvalue())


class VideoEncodingTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_encode_episode_frames_creates_mp4_and_deletes_pngs(self):
        with TemporaryDirectory() as tmpdir:
            ep_dir = Path(tmpdir) / "episode-0"
            ep_dir.mkdir()
            for idx in range(6):
                arr = np.full((48, 64, 3), idx * 30, dtype=np.uint8)
                encoded = {
                    "base64": base64.b64encode(arr.tobytes()).decode("ascii"),
                    "dtype": "uint8",
                    "shape": [48, 64, 3],
                }
                write_png(encoded, ep_dir / f"{idx * 2:05d}.png", 1)
            mp4 = encode_episode_frames(ep_dir, frame_every=2, hold_seconds=0.5, remove_pngs=True)
            self.assertIsNotNone(mp4)
            self.assertTrue(mp4.is_file())
            self.assertGreater(mp4.stat().st_size, 0)
            self.assertFalse(ep_dir.exists())


class HarnessesTest(unittest.TestCase):
    def test_api_key_env_name_selection(self):
        self.assertEqual(api_key_env_name("claude-code", "any"), "ANTHROPIC_API_KEY")
        self.assertEqual(api_key_env_name("codex", "any"), "OPENAI_API_KEY")
        self.assertEqual(api_key_env_name("gemini-cli", "any"), "GEMINI_API_KEY")
        self.assertEqual(api_key_env_name("rho-agent", "claude-fable-5-2"), "ANTHROPIC_API_KEY")
        self.assertEqual(api_key_env_name("rho-agent", "gpt-6.2-sol"), "OPENAI_API_KEY")
        self.assertEqual(api_key_env_name("custom", "gemini-4-neon"), "GEMINI_API_KEY")

    def test_parse_claude_code_output(self):
        stdout = json.dumps({
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "total_cost_usd": 3.45,
            "num_turns": 18,
            "result": "Folded all garments.",
            "usage": {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 500},
        })
        res = parse_claude_code_output(stdout, "", 0)
        self.assertEqual(res.status, "completed")
        self.assertAlmostEqual(res.usage["total_cost_usd"], 3.45)
        self.assertEqual(res.usage["num_turns"], 18)
        self.assertEqual(res.text, "Folded all garments.")

    def test_parse_codex_output_with_fallback_pricing(self):
        stdout = "\n".join([
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Done folding."}}),
            json.dumps({"type": "turn.completed", "usage": {
                "input_tokens": 1_000_000, "cached_input_tokens": 500_000, "output_tokens": 100_000,
            }}),
        ])
        res = parse_codex_output(stdout, "", 0, model="gpt-6.2-sol")
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.text, "Done folding.")
        # 500k uncached * $2/M + 500k cached * $0.1/M + 100k out * $10/M = $1.00 + $0.05 + $1.00 = $2.05
        self.assertAlmostEqual(res.usage["total_cost_usd"], 2.05, places=4)

    def test_parse_gemini_cli_output_with_neon_pricing(self):
        stdout = "Loaded cached credentials.\n" + json.dumps({
            "response": "All 4 garment categories folded.",
            "stats": {
                "models": {
                    "gemini-4-neon": {
                        "tokens": {
                            "prompt": 1_000_000,
                            "cached": 500_000,
                            "candidates": 50_000,
                            "thoughts": 50_000,
                        }
                    }
                }
            },
            "error": None,
        })
        res = parse_gemini_cli_output(stdout, "", 0, model="gemini-4-neon")
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.text, "All 4 garment categories folded.")
        self.assertEqual(res.usage["total_reasoning_tokens"], 50_000)
        # 500k uncached * $3/M + 500k cached * $0.15/M + 100k (cand+thoughts) * $15/M = $1.50 + $0.075 + $1.50 = $3.075
        self.assertAlmostEqual(res.usage["total_cost_usd"], 3.075, places=4)

    def test_run_custom_harness(self):
        with TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            cmd = f"{sys.executable} -c 'import pathlib, sys; print(len(pathlib.Path(sys.argv[1]).read_text()))' {{prompt_file}}"
            res = asyncio.run(run_harness(
                "custom",
                prompt="hello robot",
                system_prompt="sys",
                workspace=ws,
                store_dir=ws,
                model="gpt-6.2-sol",
                api_key="test-key",
                reasoning_effort="medium",
                max_cost_usd=5.0,
                max_wall_seconds=30.0,
                max_turns=5,
                custom_cmd=cmd,
            ))
            self.assertEqual(res.status, "completed")
            self.assertEqual(res.text.strip(), str(len("sys\n\nhello robot")))


if __name__ == "__main__":
    unittest.main()
