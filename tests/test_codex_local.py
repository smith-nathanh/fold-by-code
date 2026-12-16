"""No SSH, model calls or cloud requests. The tools use a local subprocess as the worker."""
from contextlib import chdir
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import tomllib
import unittest
from unittest.mock import patch
from uuid import uuid4

from foldkit import codex_local as local, local_tools as tools
from foldkit.harnesses import api_key_env_name
from foldkit.work_guard import SnapshotStore

TAG = "run-20261214T120000Z-abcdef"
HOST = "laundry-practice"


class LocalTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.ws = self.root / "workspace"
        (self.ws / "work").mkdir(parents=True)
        (self.root / "snapshots").mkdir()
        self.remote = self.root / "remote"
        self.remote.mkdir()

    def test_no_api_key_and_restricted_shell(self):
        with patch.dict(os.environ, dict(OPENAI_API_KEY="private", CODEX_API_KEY="private",
                                        RHO_AGENT_API_KEY="private", OPENAI_BASE_URL="untrusted")):
            env = local.clean_env()
            self.assertFalse({"OPENAI_API_KEY", "CODEX_API_KEY", "RHO_AGENT_API_KEY", "OPENAI_BASE_URL"} & env.keys())
        with self.assertRaises(ValueError):
            api_key_env_name("codex-local", "default")
        cmd = local.command(HOST, TAG, self.ws, "default", "medium")
        settings = tomllib.loads("\n".join(cmd[i+1] for i, v in enumerate(cmd) if v == "-c"))
        self.assertEqual(settings["forced_login_method"], "chatgpt")
        self.assertFalse(settings["permissions"]["research"]["network"]["enabled"])
        server = settings["mcp_servers"]["fold"]
        self.assertTrue(server["required"])
        self.assertEqual(set(server["enabled_tools"]), set(tools.TOOLS))
        self.assertEqual(server["tools"], {t: {"approval_mode": "approve"} for t in tools.TOOLS})
        self.assertEqual(settings["approval_policy"], "never")
        self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", cmd)
        self.assertNotIn("--model", cmd)
        with patch("shutil.which", return_value="local"), patch("subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "", "Logged in with API key")
            with self.assertRaisesRegex(RuntimeError, "ChatGPT"):
                local.preflight()

    def smoke_events(self, folder):
        log = folder/"local/codex.jsonl"
        log.parent.mkdir()
        log.write_text("\n".join(json.dumps(dict(type="item.completed", item=dict(
            server="fold", tool=t, status="completed", result={"content": []})))
            for t in ("practice", "image")))
        return log

    def test_smoke_requires_tools_and_robot_actions(self):
        log = self.smoke_events(self.root)
        episodes = self.root/"episode.jsonl"
        episodes.write_text('{"event":"end","targets_issued":0}')
        self.assertIn("no robot actions", local.smoke_failure(log, episodes))
        episodes.write_text('{"event":"end","targets_issued":6}')
        self.assertIsNone(local.smoke_failure(log, episodes))
        log.write_text(log.read_text().replace('"completed"', '"failed"'))
        self.assertIn("image, practice", local.smoke_failure(log, episodes))

    def test_tool_round_trip(self):
        (self.ws / "work/fold.py").write_text("print(42)")
        request = lambda name, key, arg: {"name": name, "arguments": {key: arg}}
        worker = [sys.executable, "-I", tools.__file__, "worker"]
        with chdir(self.remote):
            tools.call(request("upload", "path", "work/fold.py"), worker, self.ws)
            out = tools.call(request("practice", "command", "cat work/fold.py"), worker, self.ws)
            self.assertIn("print(42)", out["content"][0]["text"])
            path = tools.call(request("download", "path", "work/fold.py"), worker, self.ws)
            self.assertEqual(Path(path["content"][0]["text"].splitlines()[1]).read_text(), "print(42)")
            Path("x.png").write_bytes(b"\x89PNGabc")
            payload = tools.call(request("image", "path", "x.png"), worker, self.ws)
            self.assertEqual(payload["content"][0]["mimeType"], "image/png")
            (self.ws / "work/link").symlink_to(self.root)
            with self.assertRaises((OSError, ValueError)):
                tools.regular_file(self.ws, "work/link/remote/x.png")
            with self.assertRaises(ValueError):
                tools.regular_file(self.ws, "../remote/x.png")
        with self.assertRaises(ValueError):
            tools.ssh(HOST, TAG+";exit", "run")

    def test_mcp_protocol(self):
        requests = [dict(id=1, method="initialize", params={"protocolVersion": "2025-06-18"}),
                    dict(method="notifications/initialized"), dict(id=2, method="tools/list"),
                    dict(id=3, method="tools/call", params={"name": "invalid"})]
        stdin = io.StringIO("\n".join(map(json.dumps, requests)))
        with patch("sys.stdin", stdin), patch("sys.stdout", new_callable=io.StringIO) as out:
            tools.serve([], self.ws)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3])
        self.assertEqual(len(replies[1]["result"]["tools"]), 4)
        self.assertTrue(replies[2]["result"]["isError"])

    def fake_run(self, code, seconds=3, smoke=False):
        cmd = [sys.executable, "-c", "import sys, pathlib; prompt = sys.stdin.read(); "
               "assert not pathlib.Path('foldkit/placement.py').exists(); " + code]
        receipt = self.root / f"{uuid4()}.json"
        with patch.object(local, "call", return_value={"isError": False}), \
             patch.object(local, "signal_job", return_value=True) as pulse, patch.object(local, "command", return_value=cmd):
            result = local.drive(HOST, TAG, "default", "medium", Event(), self.root/"logs",
                                 seconds=seconds, smoke=smoke, receipt=receipt)
        self.assertEqual(pulse.call_args.args[-1], "finish")
        self.assertEqual(json.loads(receipt.read_text())["research_seconds"], result["research_seconds"])
        self.assertGreater(result["research_seconds"], 0)
        self.assertLessEqual(result["research_seconds"], seconds)
        return result

    def test_short_resume_is_not_a_smoke_test(self):
        done = """print('{"type":"turn.completed","usage":{"output_tokens":1}}')"""
        resumed = self.fake_run("assert 'smoke test' not in prompt and '300 seconds' in prompt; " + done, 300)
        smoke = self.fake_run("assert 'smoke test' in prompt; " + done, 900, smoke=True)
        self.assertEqual((resumed["status"], smoke["status"]), ("completed", "completed"))

    def test_accounting_and_interruption(self):
        ok = self.fake_run("""print('{"type":"turn.completed","usage":{"input_tokens":23,"output_tokens":6}}')""")
        self.assertEqual(ok["usage"]["total_input_tokens"], 23)
        self.assertNotIn("total_cost_usd", ok["usage"])
        self.assertEqual(ok["status"], "completed")
        failed = self.fake_run("""print('{"type":"error","message":"usage limit"}'); sys.exit(1)""")
        self.assertTrue(failed.get("fatal_error"))
        late = self.fake_run("import time; time.sleep(30)", seconds=.1)
        self.assertEqual(late["fatal_error"], "wall time exhausted")

    def test_guard_and_episode_count(self):
        fold = self.ws / "work/fold.py"
        fold.write_text("a = 1")
        store = SnapshotStore(self.root / "verified")
        store.record(fold.parent, episode=0, step=0)
        (self.ws / "work-guard.json").write_text(json.dumps(store.enforce(fold.parent)))
        self.assertTrue(local.checkpoint(self.ws))
        fold.write_text("a = 2")
        self.assertFalse(local.checkpoint(self.ws))
        (self.ws/"episode.jsonl").write_text('{"event":"start","episode":2}\n'*2)
        self.assertEqual(local.used_episodes(self.ws), 3)

    def test_submit_stages_no_key_and_collects_local_result(self):
        for smoke, seconds in [(True, 900), (False, 372)]:
            with self.subTest(smoke=smoke):
                self.check_submission(smoke, seconds)

    def check_submission(self, smoke, seconds):
        from importlib.util import module_from_spec, spec_from_file_location
        from unittest.mock import MagicMock
        import tarfile
        sky = MagicMock()
        task = sky.Task.from_yaml.return_value
        sky.stream_and_get.return_value = (12, None)
        sky.tail_logs.return_value = 0
        spec = spec_from_file_location("submit_fixture", local.ROOT/"scripts/submit-practice.py")
        submit = module_from_spec(spec)
        with patch.dict(sys.modules, {"sky": sky, "dotenv": MagicMock()}):
            spec.loader.exec_module(submit)
        repo = self.root / ("smoke" if smoke else "resume")
        submit.__file__ = str(repo/"scripts/submit-practice.py")

        def archive(repo, dest, args):
            with tarfile.open(dest, "w"):
                pass

        def fetch(cmd, **kwargs):
            self.assertEqual(cmd[0], "rsync")
            practice = Path(cmd[-1])/"practice-x"
            practice.mkdir()
            self.smoke_events(practice.parent)
            (practice/"episode.jsonl").write_text('{"event":"end","targets_issued":3}')
            (practice/"local-status").write_text("completed")
            return subprocess.CompletedProcess(cmd, 0)

        argv = ["submit", "--harness", "codex-local", "--train-split", str(local.ROOT/"splits/train.json"),
                "--episodes", "4", *(["--local-smoke"] if smoke else ["--local-seconds", str(seconds)])]
        with patch.object(submit, "archive", archive), patch.object(sys, "argv", argv), \
             patch.object(local, "preflight"), patch.object(local, "drive", return_value={"status":"completed"}) as drive, \
             patch.object(submit, "_load_api_key", side_effect=AssertionError("API key requested")), \
             patch("subprocess.run", side_effect=fetch):
            with patch("sys.stdout", new_callable=io.StringIO):
                submit.main()
        task.update_secrets.assert_not_called()
        self.assertEqual(drive.call_args.kwargs["smoke"], smoke)
        self.assertEqual(drive.call_args.kwargs["seconds"], seconds)
        self.assertEqual(task.update_envs.call_args.args[0]["LAUNDRY_LOCAL_SECONDS"], str(seconds))
        self.assertEqual(sky.launch.call_args.kwargs["idle_minutes_to_autostop"], 5)
        result = next((repo/"results").glob("*/practice-x/agent-result.json"))
        self.assertEqual(json.loads(result.read_text())["status"], "completed")
        self.assertTrue((result.parent/"train-summary.json").is_file())
