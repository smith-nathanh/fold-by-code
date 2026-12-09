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
    validate_harness_model_pair,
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

    def test_enforce_blocks_symlink_overwrite_and_untrusted_git_hooks(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            work = root / "work"
            work.mkdir()
            _init_git_repo(work)
            victim = root / "victim.txt"
            victim.write_text("DO_NOT_TOUCH")
            hook_ran = root / "hook_ran"
            hook = work / ".git/hooks/pre-commit"
            hook.write_text(f"#!/bin/sh\ntouch {hook_ran}\nexit 1\n")
            hook.chmod(0o755)

            store = SnapshotStore(root / "verified-work")
            (work / "fold.py").write_text("SAFE = 1\n")
            store.record(work, episode=0, step=0)

            # Replace work/fold.py with a symlink pointing outside work/
            (work / "fold.py").unlink()
            (work / "fold.py").symlink_to(victim)

            res = store.enforce(work, commit=True)
            self.assertTrue(res["reverted"])
            self.assertEqual(victim.read_text(), "DO_NOT_TOUCH")
            self.assertFalse((work / "fold.py").is_symlink())
            self.assertEqual((work / "fold.py").read_text(), "SAFE = 1\n")
            self.assertFalse(hook_ran.exists())

    def test_enforce_allows_rollback_to_baseline_and_catches_empty_work_blind_file(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            work = root / "work"
            work.mkdir()
            store = SnapshotStore(root / "verified-work")
            # Baseline inherited champion
            (work / "fold.py").write_text("CHAMPION = 1\n")
            store.record(work, episode=-1, step=0, allow_empty=False)
            # Tested v2 during episode 0
            (work / "fold.py").write_text("V2 = 2\n")
            store.record(work, episode=0, step=0)
            # Roll back to inherited champion -> must stay verified!
            (work / "fold.py").write_text("CHAMPION = 1\n")
            res = store.enforce(work, commit=False)
            self.assertEqual(res["status"], "verified")
            self.assertFalse(res["reverted"])

            # Separate empty-work session: submitted with empty work/, then wrote blind fold.py
            work2 = root / "work2"
            work2.mkdir()
            store2 = SnapshotStore(root / "verified-work-2")
            store2.record(work2, episode=0, step=0, allow_empty=True)
            (work2 / "fold.py").write_text("UNTESTED = True\n")
            res2 = store2.enforce(work2, commit=False)
            self.assertEqual(res2["status"], "reverted_untested")
            self.assertFalse((work2 / "fold.py").exists())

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

    def test_control_files_read_as_user_uses_system_python(self):
        from unittest.mock import MagicMock, patch
        import base64
        from foldkit.work_guard import control_files
        with TemporaryDirectory() as tmpdir:
            work = Path(tmpdir) / "work"
            work.mkdir()
            payload = json.dumps({"fold.py": base64.b64encode(b"x = 1\n").decode("ascii")})
            fake = MagicMock(returncode=0, stdout=payload, stderr="")
            with patch("foldkit.work_guard.subprocess.run", return_value=fake) as mock_run:
                files = control_files(work, read_as_user="laundryactor")
            self.assertEqual(files, {"fold.py": b"x = 1\n"})
            cmd = mock_run.call_args[0][0]
            self.assertEqual(cmd[:4], ["sudo", "-n", "-u", "laundryactor"])
            if Path("/usr/bin/python3").exists():
                self.assertEqual(cmd[4], "/usr/bin/python3")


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

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_encode_episode_frames_works_with_relative_path(self):
        import os
        with TemporaryDirectory() as tmpdir:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                rel_dir = Path("rel_frames/episode-0")
                rel_dir.mkdir(parents=True)
                for idx in range(3):
                    arr = np.full((31, 41, 3), idx * 40, dtype=np.uint8)  # odd dims too (M4)
                    encoded = {
                        "base64": base64.b64encode(arr.tobytes()).decode("ascii"),
                        "dtype": "uint8",
                        "shape": [31, 41, 3],
                    }
                    write_png(encoded, rel_dir / f"{idx * 2:05d}.png", 1)
                mp4 = encode_episode_frames(rel_dir, frame_every=2, hold_seconds=0.2, remove_pngs=True)
                self.assertIsNotNone(mp4)
                self.assertTrue(mp4.is_file())
                self.assertFalse(rel_dir.exists())
            finally:
                os.chdir(old_cwd)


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

    def test_harness_model_validation_and_parser_edge_cases(self):
        with self.assertRaises(ValueError):
            validate_harness_model_pair("rho-agent", "gemini-4-neon")
        with self.assertRaises(ValueError):
            validate_harness_model_pair("gemini-cli", "claude-fable-5-2")
        with self.assertRaises(ValueError):
            validate_harness_model_pair("codex", "gemini-4-neon")
        validate_harness_model_pair("gemini-cli", "gemini-4-neon")

        # Gemini preamble containing braces + trailing text
        noisy = 'Warning: skipped config {"x": 1}\n' + json.dumps({
            "response": "ok",
            "stats": {"models": {"gemini-4-neon": {"tokens": {"input": 100, "cached": 0, "candidates": 10, "thoughts": 0}}}},
        }) + "\ntrailing log\n"
        g_res = parse_gemini_cli_output(noisy, "", 0, model="gemini-4-neon")
        self.assertEqual((g_res.status, g_res.text, g_res.usage["total_input_tokens"]), ("completed", "ok", 100))

        # Claude subtype error_max_turns with is_error=False
        c_res = parse_claude_code_output(json.dumps({"subtype": "error_max_turns", "is_error": False, "result": "limit"}), "", 0)
        self.assertEqual(c_res.status, "error_max_turns")

        # Codex does not double-count non-turn.completed usage & surfaces turn.failed
        codex_out = "\n".join([
            json.dumps({"type": "item.completed", "usage": {"input_tokens": 9999, "output_tokens": 9999}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1000, "cached_input_tokens": 0, "output_tokens": 500}}),
            json.dumps({"type": "turn.failed", "message": "rate limit"}),
        ])
        x_res = parse_codex_output(codex_out, "", 0, model="gpt-6.2-sol")
        self.assertEqual(x_res.usage["total_input_tokens"], 1000)
        self.assertTrue(x_res.status.startswith("error("))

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


class FinalizeTest(unittest.TestCase):
    def test_hand_over_writes_logs_runs_checks_and_commits(self):
        from foldkit.finalize import finalize
        with TemporaryDirectory() as tmp:
            ws = Path(tmp)
            work, scratch = ws / "work", ws / "scratch"
            (scratch / "runs").mkdir(parents=True)
            work.mkdir()
            (work / "__init__.py").write_text("")
            (work / "fold.py").write_text("VALUE = 1\n")
            (work / "test_offline.py").write_text(
                "import os\nprint('bridge', os.environ['LAUNDRY_URL'])\nraise SystemExit(3)\n")
            git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(work)]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)
            # Left uncommitted by an actor that was cut off mid-session.
            (work / "fold.py").write_text("VALUE = 2\n")
            (scratch / "runs" / "results.log").write_text("g0 ok 299\n")
            (scratch / "probe.py").write_text("print('throwaway')\n")
            (scratch / "big.log").write_text("x" * (300 * 1024))
            rows = [
                {"episode": 0, "category": "pant_long", "garment_index": 3, "start_index": 0,
                 "start_attempt": 0, "steps": 361, "reason": "reset", "code": "abc1234567",
                 "checks_passed": [True, False, True], "demo": 0},
                {"episode": 1, "category": "pant_short", "garment_index": 0, "start_index": 1,
                 "start_attempt": 0, "steps": 89, "reason": "success", "code": None},
            ]
            report = finalize(ws, rows, "20261205T000000Z")
            out = work / "logs" / "session-20261205T000000Z"
            self.assertEqual((out / "episodes.tsv").read_text().splitlines()[1:], [
                "0\tpant_long\t3\t0\t0\t361\treset\tabc1234567\t101\t0" + "\t" * 6,
                "1\tpant_short\t0\t1\t0\t89\tsuccess\t\t\t" + "\t" * 6,
            ])
            self.assertEqual((report["episodes"], report["folded"]), (2, 1))
            self.assertEqual(report["scratch_logs"], ["runs/results.log"])
            self.assertFalse((out / "scratch" / "probe.py").exists())
            self.assertFalse((out / "scratch" / "big.log").exists())
            imported, scan, offline = report["checks"]
            self.assertEqual((imported["returncode"], scan["returncode"]), (0, 0))
            self.assertEqual(offline["returncode"], 3)
            self.assertIn("bridge http://127.0.0.1:9", offline["tail"])
            self.assertIn("exit 3", (out / "checks.txt").read_text())
            self.assertTrue(report["commit"]["committed"])
            self.assertEqual(subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True).stdout, "")
            self.assertEqual(subprocess.run([*git, "show", "HEAD:fold.py"], capture_output=True, text=True).stdout,
                             "VALUE = 2\n")
            # No bridge and nothing new: still reports, and the second commit is a no-op apart from its own logs.
            (work / "fold.py").write_text("def run(o):\n    return o.get('fold_checks')\n")
            again = finalize(ws, None, "20261205T000000Z")
            self.assertEqual((again["checks"][1]["returncode"], again["checks"][1]["tail"]), (1, "found in: fold.py"))
            self.assertTrue(again["commit"]["committed"])
            again = finalize(ws, None, "20261205T000000Z")
            self.assertIsNone(again["episodes"])
            self.assertEqual(again["commit"].get("reason"), "clean")


if __name__ == "__main__":
    unittest.main()
