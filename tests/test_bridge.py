import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from laundry_robot import Robot
from laundry_robot.bridge import Episode, server_for


def observation():
    pixel = {"base64": "AP8A", "dtype": "uint8", "shape": [1, 1, 3]}
    return {"observation.state": [0.0]*12, "check_status": [True],
            **{f"observation.images.{key}_rgb": pixel for key in ("top", "left", "right")}}


class BridgeTest(unittest.TestCase):
    def test_localhost_episode(self):
        trace = io.StringIO()
        episode = Episode("shirt", "top_long", 7, 4, trace, timeout=3)
        with server_for(episode, 0) as server:
            listener = Thread(target=server.serve_forever)
            listener.start()
            robot = Robot(f"http://127.0.0.1:{server.server_port}")
            simulator = Robot(server.simulator_url)
            commands = []

            def simulate():
                self.assertEqual(simulator._post("/launch_config", {}), {**episode.task, "budget": 4})
                simulator._post("/ping", {})
                commands.append(simulator._post("/next_task", {}))
                simulator._post("/reset", {})
                for step in range(3):
                    sensors = observation()
                    sensors["observation.state"] = [step/10]*12
                    commands.append(simulator._post("/infer", sensors))
                simulator._post("/update_check_status", {"check_status": [True]})
                commands.append(simulator._post("/next_task", {}))

            worker = Thread(target=simulate)
            worker.start()
            try:
                obs = robot.observe()
                self.assertEqual(len(obs["grippers"]["left"]), 3)
                self.assertTrue(0 < obs["stall_seconds_left"] <= 3)
                spec = robot.spec()
                self.assertEqual((spec["action_budget"], spec["max_chunk"]), (4, 300))
                self.assertEqual(len(spec["arm_joint_order"]), 6)
                for path in ("/launch_config", "/infer", "/update_check_status", "/next_task"):
                    with self.assertRaisesRegex(RuntimeError, "403"):
                        robot._post(path, {})
                self.assertNotIn("check_status", obs)
                with TemporaryDirectory() as tmp:
                    file = Path(tmp, "top.png")
                    robot.photo(obs, "top", file)
                    self.assertTrue(file.read_bytes().startswith(b"\x89PNG"))
                with self.assertRaisesRegex(RuntimeError, "finite"):
                    robot.submit(obs["frame"], [[1]*11])
                hold = [obs["joints"]]
                after = robot.submit(obs["frame"], hold)
                self.assertEqual((after["step"], after["remaining"]), (1, 3))
                self.assertEqual(after["joints"], [0.1]*12)
                rows = [[0.1]*12, [0.2]*12, [0.3]*12]
                end = robot.submit(after["frame"], rows)
                self.assertEqual(end, {"done": True, "reason": "success", "targets_issued": 3})
                with self.assertRaisesRegex(RuntimeError, "expired"):
                    robot.submit(obs["frame"], rows)
                worker.join(4)
                self.assertFalse(worker.is_alive())
                self.assertEqual(commands, [episode.task, {"actions": hold[0]}, {"actions": rows[0]},
                                             {"actions": rows[1]}, {"shutdown": True}])
                events = [json.loads(line) for line in trace.getvalue().splitlines()]
                self.assertEqual([e["step"] for e in events if e["event"] == "progress"], [0, 1, 2, 3])
                self.assertEqual(events[-1]["reason"], "success")
            finally:
                server.shutdown()
                listener.join()
                worker.join(4)

    def test_timeout_and_budget(self):
        episode = Episode("shirt", "top_long", 7, 1, io.StringIO(), timeout=0.01)
        episode.handle("/next_task", {})
        self.assertEqual(episode.handle("/infer", observation()), {"stop": True})
        self.assertEqual(episode.handle("/actor/observe", {})["reason"], "actor_timeout")

        episode = Episode("shirt", "top_long", 7, 1, io.StringIO(), timeout=2)
        episode.handle("/next_task", {})
        worker = Thread(target=episode.handle, args=("/infer", observation()))
        worker.start()
        frame = episode.handle("/actor/observe", {})["frame"]
        with self.assertRaisesRegex(ValueError, "budget"):
            episode.handle("/actor/submit", {"frame": frame, "targets": [[0]*12]*2})
        episode.handle("/actor/submit", {"frame": frame, "targets": [[0]*12]})
        worker.join(3)
        episode.handle("/next_task", {})
        self.assertEqual(episode.handle("/actor/observe", {})["reason"], "budget")
