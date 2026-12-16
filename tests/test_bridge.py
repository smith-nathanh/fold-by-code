import io
import json
import os
from contextlib import chdir
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest

from foldkit import Robot
from foldkit.bridge import Session, server_for
from foldkit.sim_supervisor import supervise


def observation():
    pixel = {"base64": "AP8A", "dtype": "uint8", "shape": [1, 1, 3]}
    return {"observation.state": [0.0]*12, "check_status": [True],
            **{f"observation.images.{key}_rgb": pixel for key in ("top", "left", "right")}}


class BridgeTest(unittest.TestCase):
    def test_localhost_episode(self):
        trace = io.StringIO()
        episode = Session("shirt", "top_long", 7, 4, trace, timeout=3)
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
                with self.assertRaisesRegex(RuntimeError, "only in Train"):
                    robot.record_review()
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
                self.assertEqual(
                    {k: end[k] for k in ("done", "reason", "targets_issued", "episode",
                                         "episodes_left", "start_index", "starts_folded")},
                    {"done": True, "reason": "success", "targets_issued": 3,
                     "episode": 0, "episodes_left": 0, "start_index": 0, "starts_folded": 1},
                )
                self.assertNotIn("frame", end)
                self.assertEqual(end["joints"], [0.2]*12)
                self.assertEqual(robot.rgb(end, "top").tolist(), [[[0, 255, 0]]])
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
        episode = Session("shirt", "top_long", 7, 1, io.StringIO(), timeout=0.01)
        episode.handle("/next_task", {})
        self.assertEqual(episode.handle("/infer", observation()), {"stop": True})
        self.assertEqual(episode.handle("/actor/observe", {})["reason"], "actor_timeout")

        episode = Session("shirt", "top_long", 7, 1, io.StringIO(), timeout=2)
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

    def simulated(self, session, episodes_seen, readings=None):
        """Play the simulator's side: ask for tasks and actions until told to shut down."""
        while not session.handle("/next_task", {}).get("shutdown"):
            session.handle("/reset", {"garment_info": {"object_initial_pose": [1, 2]}})
            steps = 0
            while True:
                sensors = observation()
                if readings and steps in readings:
                    sensors["observation.state"] = readings[steps]
                if session.handle("/infer", sensors).get("stop"):
                    break
                steps += 1
            episodes_seen.append(steps)

    def test_reset_starts_another_episode(self):
        trace = io.StringIO()
        session = Session("shirt", "top_long", 7, 5, trace, timeout=3, episodes=2)
        lengths = []
        worker = Thread(target=self.simulated, args=(session, lengths))
        worker.start()
        first = session.handle("/actor/observe", {})
        self.assertEqual((first["episode"], first["episodes_left"]), (0, 1))
        session.handle("/actor/submit", {"frame": first["frame"], "targets": [[0]*12]*2})
        self.assertEqual(session.handle("/actor/observe", {})["step"], 2)
        second = session.handle("/actor/reset", {})
        self.assertEqual((second["episode"], second["step"], second["remaining"]), (1, 0, 5))
        with self.assertRaisesRegex(ValueError, "no episodes left"):
            session.handle("/actor/reset", {})
        session.handle("/actor/submit", {"frame": second["frame"], "targets": [[0]*12]*5})
        end = session.handle("/actor/observe", {})
        self.assertEqual((end["reason"], end["episodes_left"]), ("budget", 0))
        worker.join(4)
        self.assertEqual(lengths, [2, 5])
        events = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([(e["episode"], e["reason"]) for e in events if e["event"] == "episode_end"],
                         [(0, "reset"), (1, "budget")])
        self.assertEqual([e["episode"] for e in events if e["event"] == "reset"], [0, 1])
        # The actor can read the same record; outside practice pools it names no garment.
        self.assertEqual(session.handle("/actor/history", {})["episodes"], [
            {"episode": 0, "start_index": 0, "start_attempt": 0, "steps": 2, "reason": "reset", "code": None},
            {"episode": 1, "start_index": 0, "start_attempt": 1, "steps": 5, "reason": "budget", "code": None},
        ])

    def test_budget_end_waits_for_the_actor_between_episodes(self):
        session = Session("shirt", "top_long", 7, 1, io.StringIO(), timeout=3, episodes=2)
        lengths = []
        worker = Thread(target=self.simulated, args=(session, lengths))
        worker.start()
        first = session.handle("/actor/observe", {})
        session.handle("/actor/submit", {"frame": first["frame"], "targets": [[0]*12]})
        between = session.handle("/actor/observe", {})
        self.assertEqual((between["reason"], between["episodes_left"]), ("budget", 1))
        self.assertEqual(session.handle("/actor/reset", {})["episode"], 1)
        with session.changed:
            session.finish("test_over")
        worker.join(4)
        self.assertFalse(worker.is_alive())

    def test_diverged_physics_ends_the_episode_mid_chunk(self):
        session = Session("shirt", "top_long", 7, 9, io.StringIO(), timeout=3)
        lengths = []
        worker = Thread(target=self.simulated, args=(session, lengths, {2: [0.0]*11 + [3e7]}))
        worker.start()
        first = session.handle("/actor/observe", {})
        session.handle("/actor/submit", {"frame": first["frame"], "targets": [[0]*12]*6})
        end = session.handle("/actor/observe", {})
        self.assertEqual((end["reason"], end["targets_issued"]), ("simulator_unstable", 2))
        self.assertNotIn("images", end)
        self.assertNotIn("joints", end)
        worker.join(4)
        self.assertEqual(lengths, [2])

    def test_sim_exited_ends_session_and_unblocks_actor(self):
        session = Session("shirt", "top_long", 7, 5, io.StringIO(), timeout=3, episodes=4)
        session.handle("/next_task", {})
        result = []
        actor = Thread(target=lambda: result.append(session.handle("/actor/observe", {})))
        actor.start()
        session.handle("/sim_exited", {"reason": "simulator_exited_134"})
        actor.join(3)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["done"], result[0]["reason"], result[0]["episodes_left"]),
                         (True, "simulator_exited_134", 0))
        with self.assertRaisesRegex(ValueError, "no episodes left"):
            session.handle("/actor/reset", {})

    def test_varied_starts_retry_cap_and_advance_skips_folded(self):
        poses = [[0.0, 0, 0.67, 0, 0, 90],
                 [0.1, 0, 0.67, 0, 0, 90],
                 [0.2, 0, 0.67, 0, 0, 90]]
        session = Session("shorts", "pant_short", 0, 5, io.StringIO(), timeout=3,
                          episodes=5, poses=poses, max_attempts_per_start=2)
        seen_poses = []

        def simulate():
            while True:
                task = session.handle("/next_task", {})
                if task.get("shutdown"):
                    return
                seen_poses.append(task["initial_pose"][0])
                session.handle("/reset", {})
                ep = task["ep_idx"]
                steps = 0
                while True:
                    reply = session.handle("/infer", observation())
                    if reply.get("stop"):
                        break
                    steps += 1
                    # Episode 2 (start 1) succeeds after one action.
                    if ep == 2 and steps == 1:
                        session.handle("/update_check_status", {"check_status": [True]})
                        break

        worker = Thread(target=simulate)
        worker.start()
        try:
            obs0 = session.handle("/actor/observe", {})
            self.assertEqual((obs0["start_index"], obs0["start_attempt"], obs0["can_retry_same_start"]),
                             (0, 0, True))
            # Retry same start once (allowed).
            obs1 = session.handle("/actor/reset", {"same_start": True})
            self.assertEqual((obs1["start_index"], obs1["start_attempt"], obs1["can_retry_same_start"]),
                             (0, 1, False))
            # Exceeding max_attempts_per_start is rejected.
            with self.assertRaisesRegex(ValueError, "attempt limit"):
                session.handle("/actor/reset", {"same_start": True})
            # Default reset advances to start 1.
            obs2 = session.handle("/actor/reset", {})
            self.assertEqual((obs2["start_index"], obs2["start_attempt"]), (1, 0))
            # Start 1 succeeds on one step; same_start retry is now forbidden.
            session.handle("/actor/submit", {"frame": obs2["frame"], "targets": [[0]*12]})
            done2 = session.handle("/actor/observe", {})
            self.assertEqual((done2["reason"], done2["starts_folded"], done2["can_retry_same_start"]),
                             ("success", 1, False))
            self.assertIn("images", done2)
            with self.assertRaisesRegex(ValueError, "already folded"):
                session.handle("/actor/reset", {"same_start": True})
            # Advance to start 2, then wrap around skipping folded start 1 -> back to start 0.
            obs3 = session.handle("/actor/reset", {})
            self.assertEqual(obs3["start_index"], 2)
            obs4 = session.handle("/actor/reset", {})
            self.assertEqual(obs4["start_index"], 0)
            with session.changed:
                session.finish("test_done")
        finally:
            worker.join(4)
        self.assertEqual(seen_poses, [0.0, 0.0, 0.1, 0.2, 0.0])

    def test_task_manifest_switches_garment_and_seed_privately(self):
        tasks = [
            {"garment": "Pant_Short_Seen_0", "kind": "pant_short", "seed": 100, "reseed_garment_rng": True},
            {"garment": "Pant_Long_Seen_0", "kind": "pant_long", "seed": 101, "reseed_garment_rng": True},
        ]
        session = Session("ignored", "pant_short", 0, 5, io.StringIO(), timeout=3,
                          episodes=3, tasks=tasks, max_attempts_per_start=2)
        seen_tasks = []

        def simulate():
            while True:
                task = session.handle("/next_task", {})
                if task.get("shutdown"):
                    return
                seen_tasks.append((task["garment_name"], task["garment_type"],
                                   task["seed"], task.get("reseed_garment_rng")))
                session.handle("/reset", {})
                while not session.handle("/infer", observation()).get("stop"):
                    pass

        worker = Thread(target=simulate)
        worker.start()
        try:
            obs0 = session.handle("/actor/observe", {})
            self.assertNotIn("garment_name", obs0)
            self.assertNotIn("garment_type", obs0)
            self.assertNotIn("practice_category", obs0)
            spec = session.handle("/actor/spec", {})
            self.assertEqual((spec["starts"], spec["varied_starts"]), (2, True))
            self.assertNotIn("garment_name", spec)
            self.assertNotIn("practice_pool", spec)
            with self.assertRaises(ValueError):
                session.handle("/actor/reset", {"category": "pant_long"})
            obs1 = session.handle("/actor/reset", {"same_start": True})
            self.assertEqual((obs1["start_index"], obs1["start_attempt"]), (0, 1))
            obs2 = session.handle("/actor/reset", {})
            self.assertEqual((obs2["start_index"], obs2["start_attempt"]), (1, 0))
            with session.changed:
                session.finish("test_done")
        finally:
            worker.join(4)
        self.assertEqual(seen_tasks, [
            ("Pant_Short_Seen_0", "pant_short", 100, True),
            ("Pant_Short_Seen_0", "pant_short", 100, True),
            ("Pant_Long_Seen_0", "pant_long", 101, True),
        ])

    def test_practice_pool_allows_agent_category_switching_within_train_pool(self):
        pool = {
            "pant_short": ["Pant_Short_Seen_0", "Pant_Short_Seen_1"],
            "pant_long": ["Pant_Long_Seen_0", "Pant_Long_Seen_1"],
            "top_long": ["Top_Long_Seen_0"],
        }
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 5, io.StringIO(), timeout=3,
                          episodes=6, practice_pool=pool, seed_base=100, max_attempts_per_start=2)
        seen_tasks = []

        def simulate():
            while True:
                task = session.handle("/next_task", {})
                if task.get("shutdown"):
                    return
                seen_tasks.append((task["garment_name"], task["garment_type"],
                                   task["seed"], task.get("reseed_garment_rng")))
                session.handle("/reset", {})
                while not session.handle("/infer", observation()).get("stop"):
                    pass

        worker = Thread(target=simulate)
        worker.start()
        try:
            spec = session.handle("/actor/spec", {})
            self.assertEqual(spec["practice_pool"], {"pant_short": 2, "pant_long": 2, "top_long": 1})
            obs0 = session.handle("/actor/observe", {})
            self.assertEqual((obs0["practice_category"], obs0["practice_garment_index"]), ("pant_short", 0))
            self.assertNotIn("garment_name", obs0)
            # Invalid category and conflicting same_start + category are rejected.
            with self.assertRaises(ValueError):
                session.handle("/actor/reset", {"category": "unknown_cat"})
            with self.assertRaises(ValueError):
                session.handle("/actor/reset", {"category": "pant_long", "same_start": True})
            with self.assertRaises(ValueError):
                session.handle("/actor/reset", {"category": "top_long", "garment_index": 3})
            # Switch category to pant_long, retry exact same start, then pick garment_index=1, then top_long.
            obs1 = session.handle("/actor/reset", {"category": "pant_long"})
            self.assertEqual((obs1["practice_category"], obs1["practice_garment_index"]), ("pant_long", 0))
            obs2 = session.handle("/actor/reset", {"same_start": True})
            self.assertEqual((obs2["practice_category"], obs2["start_attempt"]), ("pant_long", 1))
            with self.assertRaises(ValueError):
                session.handle("/actor/reset", {"same_start": True})
            obs3 = session.handle("/actor/reset", {"category": "pant_long", "garment_index": 1})
            self.assertEqual((obs3["practice_category"], obs3["practice_garment_index"]), ("pant_long", 1))
            obs4 = session.handle("/actor/reset", {"category": "top_long"})
            self.assertEqual((obs4["practice_category"], obs4["practice_garment_index"]), ("top_long", 0))
            history = session.handle("/actor/history", {})["episodes"]
            self.assertEqual(
                [(h["episode"], h["category"], h["garment_index"], h["start_attempt"], h["reason"]) for h in history],
                [(0, "pant_short", 0, 0, "reset"), (1, "pant_long", 0, 0, "reset"),
                 (2, "pant_long", 0, 1, "reset"), (3, "pant_long", 1, 0, "reset")])
            self.assertFalse(any("Seen" in json.dumps(h) for h in history))
            with session.changed:
                session.finish("test_done")
        finally:
            worker.join(4)
        self.assertEqual(seen_tasks, [
            ("Pant_Short_Seen_0", "pant_short", 100, True),
            ("Pant_Long_Seen_0", "pant_long", 101, True),
            ("Pant_Long_Seen_0", "pant_long", 101, True),
            ("Pant_Long_Seen_1", "pant_long", 102, True),
            ("Top_Long_Seen_0", "top_long", 103, True),
        ])

    def test_practice_start_replays_completed_positions_without_advancing_draws(self):
        session = Session("shorts", "pant_short", 0, 5, io.StringIO(), timeout=3, episodes=5,
                          practice_pool={"pant_short": ["shorts"]}, max_attempts_per_start=2)
        seen = []

        def simulate():
            while True:
                task = session.handle("/next_task", {})
                if task.get("shutdown"):
                    return
                seen.append((task["garment_name"], task["seed"], task["reseed_garment_rng"]))
                if not session.handle("/infer", observation()).get("stop"):
                    session.handle("/update_check_status", {"check_status": [True]})

        worker = Thread(target=simulate)
        worker.start()
        try:
            obs = session.handle("/actor/observe", {})
            for invalid in ({"practice_start": 1}, {"practice_start": False},
                            {"practice_start": 0, "garment_index": 0},
                            {"practice_start": 0, "same_start": True}):
                with self.assertRaises(ValueError):
                    session.handle("/actor/reset", invalid)
            session.handle("/actor/submit", {"frame": obs["frame"], "targets": [[0]*12]})
            self.assertEqual(session.handle("/actor/observe", {})["reason"], "success")
            with self.assertRaisesRegex(ValueError, "already folded"):
                session.handle("/actor/reset", {"same_start": True})
            for request, expected in [({}, (1, 0)), ({"practice_start": 0}, (0, 1)),
                                      ({"practice_start": 1}, (1, 1)), ({}, (2, 0))]:
                frame = session.handle("/actor/reset", request)
                self.assertEqual((frame["start_index"], frame["start_attempt"]), expected)
                self.assertEqual(frame["starts_folded"], 1)
                if expected == (1, 1):
                    with self.assertRaisesRegex(ValueError, "attempt limit"):
                        session.handle("/actor/reset", {"practice_start": 0})
            self.assertEqual(frame["starts_total"], 3)
            self.assertEqual(frame["episodes_left"], 0)
        finally:
            with session.changed:
                session.finish("test_done")
            worker.join(4)
        self.assertEqual(seen, [("shorts", seed, True) for seed in (100, 101, 100, 101, 102)])
        blind = Session("shorts", "pant_short", 0, 5, io.StringIO(), episodes=2)
        with self.assertRaisesRegex(ValueError, "only in Train"):
            blind.handle("/actor/reset", {"practice_start": 0})

    def test_sim_crash_mid_reset_surfaces_simulator_exited_not_reset(self):
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 5, io.StringIO(), timeout=3,
                          episodes=3, tasks=[
                              {"garment": "Pant_Short_Seen_0", "kind": "pant_short", "seed": 1},
                              {"garment": "Pant_Long_Seen_0", "kind": "pant_long", "seed": 2},
                          ])

        def simulate():
            session.handle("/next_task", {})
            session.handle("/reset", {})
            while not session.handle("/infer", observation()).get("stop"):
                pass
            # Crash during transition before next episode starts.
            session.handle("/sim_exited", {"reason": "simulator_exited_134"})

        worker = Thread(target=simulate)
        worker.start()
        try:
            obs0 = session.handle("/actor/observe", {})
            self.assertFalse(obs0.get("done"))
            res = session.handle("/actor/reset", {})
            self.assertTrue(res["done"])
            self.assertEqual(res["reason"], "simulator_exited_134")
            self.assertEqual(res["episodes_left"], 0)
        finally:
            worker.join(4)

    def test_reset_returns_immediately_when_next_episode_unstable_on_step_zero(self):
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 5, io.StringIO(), timeout=2,
                          episodes=3, tasks=[
                              {"garment": "Pant_Short_Seen_0", "kind": "pant_short", "seed": 1},
                              {"garment": "Pant_Long_Seen_0", "kind": "pant_long", "seed": 2},
                              {"garment": "Top_Short_Seen_0", "kind": "top_short", "seed": 3},
                          ])

        def simulate():
            for ep in range(2):
                task = session.handle("/next_task", {})
                if task.get("shutdown"):
                    return
                session.handle("/reset", {})
                if ep == 0:
                    while not session.handle("/infer", observation()).get("stop"):
                        pass
                else:
                    # Step 0 diverges immediately with episodes_left > 0.
                    bad = observation()
                    bad["observation.state"] = [9.0] * 12
                    session.handle("/infer", bad)
                    session.handle("/next_task", {})
                    return

        worker = Thread(target=simulate)
        worker.start()
        try:
            session.handle("/actor/observe", {})
            # Must wake immediately instead of timing out!
            res = session.handle("/actor/reset", {})
            self.assertTrue(res["done"])
            self.assertEqual(res["reason"], "simulator_unstable")
            self.assertEqual(res["episode"], 1)
            self.assertEqual(res["episodes_left"], 1)
            with session.changed:
                session.finish("test_done")
        finally:
            worker.join(4)

    def test_actor_reset_disabled_and_final_episode_retry_flag(self):
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 5, io.StringIO(), timeout=3,
                          episodes=1)
        worker = Thread(target=self.simulated, args=(session, []))
        worker.start()
        try:
            obs = session.handle("/actor/observe", {})
            self.assertEqual(obs["episodes_left"], 0)
            self.assertFalse(obs["can_retry_same_start"])
            session.actor_reset_allowed = False
            with self.assertRaises(ValueError):
                session.handle("/actor/reset", {})
            with session.changed:
                session.finish("test_done")
        finally:
            worker.join(4)

    def test_evaluation_policy_only_sees_current_trial(self):
        tasks = [dict(garment=f"shirt{i}", kind="top_long", seed=i) for i in range(3)]
        session = Session("shirt0", "top_long", 0, 2, io.StringIO(), tasks=tasks, episodes=3,
                          timeout=3, max_attempts_per_start=1)

        def simulate():
            for index in range(3):
                session.handle("/next_task", {})
                session.handle("/reset", {})
                sensors = observation()
                sensors["observation.images.top_rgb"] = {"marker": index}
                sensors["scene"] = {"top_camera_position": [0, 0, 1], "episode": index}
                session.handle("/infer", sensors)
                if index == 1:
                    session.handle("/infer", sensors)
                    session.handle("/infer", sensors)
                else:
                    session.handle("/update_check_status", {"check_status": [True]})

        worker = Thread(target=simulate)
        worker.start()
        try:
            for index, reason in enumerate(("success", "budget", "success")):
                actual = session.handle("/actor/reset" if index else "/actor/observe", {})
                self.assertEqual(actual["episode"], index)
                session.actor_reset_allowed = False
                with self.assertRaisesRegex(ValueError, "resets are disabled"):
                    session.handle("/actor/reset", {})
                with self.assertRaises(ValueError):
                    session.handle("/actor/observe", {"reset_episode": 0})
                spec = session.handle("/actor/spec", {})
                self.assertEqual((spec["episodes"], spec["starts"], spec["varied_starts"],
                                  spec["max_attempts_per_start"]), (1, 1, False, 1))
                self.assertEqual(spec["action_budget"], 2)
                self.assertEqual(spec["scene"], {"top_camera_position": [0, 0, 1]})
                while True:
                    obs = session.handle("/actor/observe", {})
                    self.assertEqual((obs["episode"], obs["episodes_left"], obs["start_index"],
                                      obs["start_attempt"], obs["starts_total"], obs["starts_folded"],
                                      obs["can_retry_same_start"]),
                                     (0, 0, 0, 0, 1, int(obs.get("reason") == "success"), False))
                    self.assertEqual(session.handle("/actor/budget", {}), {"episodes_left": 0})
                    self.assertEqual(session.handle("/actor/history", {}), {"episodes": []})
                    self.assertEqual(session.handle("/actor/trail", {})["frames"],
                                     [{"step": 0, "image": {"marker": index}}])
                    if obs.get("done"):
                        self.assertEqual(obs["reason"], reason)
                        break
                    self.assertEqual(obs["remaining"], 2 - obs["step"])
                    session.handle("/actor/submit", {"frame": obs["frame"], "targets": [[0]*12]})
                session.actor_reset_allowed = True
                actual = session.handle("/actor/observe", {})
                self.assertEqual((actual["episode"], actual["start_index"], actual["starts_total"],
                                  actual["starts_folded"]), (index, index, 3, 1 + int(index == 2)))
                self.assertEqual(len(session.handle("/actor/history", {})["episodes"]), index + 1)
        finally:
            with session.changed:
                session.finish("test_done")
            worker.join(4)

    def test_overhead_frames_are_saved_for_replay(self):
        with TemporaryDirectory() as tmp:
            session = Session("shirt", "top_long", 7, 7, io.StringIO(), timeout=3,
                              frames=Path(tmp), frame_every=3)
            lengths = []
            worker = Thread(target=self.simulated, args=(session, lengths))
            worker.start()
            first = session.handle("/actor/observe", {})
            session.handle("/actor/submit", {"frame": first["frame"], "targets": [[0]*12]*7})
            session.handle("/actor/observe", {})
            worker.join(4)
            saved = sorted(p.name for p in Path(tmp, "episode-0").iterdir())
            self.assertEqual(saved, ["00000.png", "00003.png", "00006.png"])
            self.assertTrue(Path(tmp, "episode-0", saved[0]).read_bytes().startswith(b"\x89PNG"))


class DemoReplayTest(unittest.TestCase):
    def test_each_demonstration_gets_its_pose_and_its_commands(self):
        from foldkit.demo_replay import HOLD, replay

        demos = [{"index": 3, "pose": [0.1, 0.2, 0.67, 1, 2, 90], "actions": [[0.1]*12, [0.2]*12]},
                 {"index": 8, "pose": [-0.1, 0, 0.67, 3, 4, 90], "actions": [[0.3]*12]}]
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "episode.jsonl")
            with path.open("x") as trace:
                session = Session("shorts", "pant_short", 0, 2 + HOLD, trace, timeout=5,
                                  episodes=2, poses=[demo["pose"] for demo in demos])
                with server_for(session, 0) as server:
                    listener = Thread(target=server.serve_forever)
                    listener.start()
                    simulator = Robot(server.simulator_url)
                    received = []

                    def simulate():
                        while True:
                            task = simulator._post("/next_task", {})
                            if task.get("shutdown"):
                                return
                            received.append([])
                            # The second garment "folds" as soon as the demonstration ends.
                            folds_at = 1 if len(received) == 2 else None
                            simulator._post("/reset", {"garment_info": {
                                "object_initial_pose": {"Garment": task["initial_pose"]}}})
                            while True:
                                reply = simulator._post("/infer", observation())
                                if reply.get("stop"):
                                    break
                                received[-1].append(reply["actions"][0])
                                if len(received[-1]) == folds_at:
                                    simulator._post("/update_check_status", {"check_status": [True]})
                                    break

                    worker = Thread(target=simulate)
                    worker.start()
                    try:
                        results = replay(Robot(f"http://127.0.0.1:{server.server_port}"), demos, path)
                        with session.changed:
                            session.finish("replay_complete")
                    finally:
                        worker.join(5)
                        server.shutdown()
                        listener.join()
        self.assertEqual(received[0][:2], [0.1, 0.2])
        self.assertEqual(len(received[0]), 2 + HOLD)
        self.assertEqual(received[1], [0.3])
        self.assertEqual([r["ended"] for r in results], ["budget", "success"])
        self.assertEqual([r["pose_error"] for r in results], [0, 0])


class ChoosePoseTest(unittest.TestCase):
    def run_session(self, choose_pose):
        session = Session("shorts", "pant_short", 0, 5, io.StringIO(), timeout=5, episodes=3,
                          choose_pose=choose_pose)
        with server_for(session, 0) as server:
            listener = Thread(target=server.serve_forever)
            listener.start()
            simulator = Robot(server.simulator_url)
            tasks = []

            def simulate():
                while True:
                    task = simulator._post("/next_task", {})
                    if task.get("shutdown"):
                        return
                    tasks.append(task.get("initial_pose"))
                    simulator._post("/reset", {})
                    while not simulator._post("/infer", observation()).get("stop"):
                        pass

            worker = Thread(target=simulate)
            worker.start()
            robot = Robot(f"http://127.0.0.1:{server.server_port}")
            try:
                robot.observe()
                pose = [0.1, 0.2, 0.67, 1, 2, 90]
                try:
                    robot._post("/actor/reset", {"pose": pose})
                    refused = None
                except RuntimeError as error:
                    refused = str(error)
                    robot.reset()
                robot.reset()
                with session.changed:
                    session.finish("done")
            finally:
                worker.join(5)
                server.shutdown()
                listener.join()
        return tasks, refused

    def test_a_diagnosis_session_places_the_garment_for_one_episode(self):
        tasks, refused = self.run_session(True)
        self.assertIsNone(refused)
        self.assertEqual(tasks, [None, [0.1, 0.2, 0.67, 1, 2, 90], None])

    def test_an_ordinary_session_refuses_a_pose(self):
        tasks, refused = self.run_session(False)
        self.assertIn("does not let the actor place the garment", refused)
        self.assertEqual(tasks, [None, None, None])


class SimSupervisorRecoveryTest(unittest.TestCase):
    def test_sim_restarting_replays_stalled_episode_without_burning_slot(self):
        pool = {
            "pant_short": ["Pant_Short_Seen_0"],
            "pant_long": ["Pant_Long_Seen_0", "Pant_Long_Seen_1"],
        }
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 5, io.StringIO(), timeout=3,
                          episodes=4, practice_pool=pool, seed_base=100)
        ep1_tasks = []

        def sim_one():
            t0 = session.handle("/next_task", {"session_id": "sim1"})
            session.handle("/reset", {"session_id": "sim1"})
            while not session.handle("/infer", {"session_id": "sim1", **observation()}).get("stop"):
                pass
            t1 = session.handle("/next_task", {"session_id": "sim1"})
            ep1_tasks.append((t1["ep_idx"], t1["garment_name"], t1["seed"]))
            # Simulate a deadlock inside env.switch_garment(): never sends /infer!

        w1 = Thread(target=sim_one)
        w1.start()
        obs0 = session.handle("/actor/observe", {})
        self.assertEqual((obs0["episode"], obs0["episodes_left"]), (0, 3))

        reset_result = []
        actor = Thread(target=lambda: reset_result.append(session.handle("/actor/reset", {"category": "pant_long"})))
        actor.start()
        w1.join(3)
        self.assertEqual(ep1_tasks, [(1, "Pant_Long_Seen_0", 101)])

        health = session.handle("/sim_health", {})
        self.assertIsNotNone(health["awaiting_first_frame_s"])
        self.assertEqual(health["episode"], 1)

        # Duplicate /actor/reset while episode 1 is awaiting frame 0 must NOT burn episode 1.
        dup_result = []
        dup_actor = Thread(target=lambda: dup_result.append(session.handle("/actor/reset", {"category": "pant_long"})))
        dup_actor.start()
        time.sleep(0.05)

        reply = session.handle("/sim_restarting", {"reason": "simulator_reset_stall"})
        self.assertTrue(reply["restarting"])
        self.assertTrue(reply["replay_episode"])
        self.assertEqual(reply["episode"], 1)

        # Fresh simulator connects with new session_id and gets the exact stalled episode.
        launch_cfg = session.handle("/launch_config", {})
        self.assertEqual((launch_cfg["garment_name"], launch_cfg["seed"]), ("Pant_Long_Seen_0", 101))

        def sim_two():
            t = session.handle("/next_task", {"session_id": "sim2"})
            ep1_tasks.append((t["ep_idx"], t["garment_name"], t["seed"]))
            session.handle("/reset", {"session_id": "sim2"})
            while not session.handle("/infer", {"session_id": "sim2", **observation()}).get("stop"):
                pass

        w2 = Thread(target=sim_two)
        w2.start()
        actor.join(3)
        dup_actor.join(3)
        with session.changed:
            session.finish("done")
        w2.join(3)

        self.assertEqual(ep1_tasks, [
            (1, "Pant_Long_Seen_0", 101),
            (1, "Pant_Long_Seen_0", 101),
        ])
        self.assertEqual(len(reset_result), 1)
        self.assertEqual((reset_result[0]["episode"], reset_result[0]["episodes_left"],
                          reset_result[0]["practice_category"]), (1, 2, "pant_long"))
        self.assertEqual(len(dup_result), 1)
        self.assertEqual(dup_result[0]["episode"], 1)

    def test_sim_restarting_mid_episode_preserves_remaining_episodes(self):
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 5, io.StringIO(), timeout=3, episodes=3)

        def sim_one():
            session.handle("/next_task", {"session_id": "sim1"})
            session.handle("/reset", {"session_id": "sim1"})
            act = session.handle("/infer", {"session_id": "sim1", **observation()})
            self.assertIn("actions", act)
            # Crash after executing step 0 (steps == 1).

        w1 = Thread(target=sim_one)
        w1.start()
        obs0 = session.handle("/actor/observe", {})
        session.handle("/actor/submit", {"frame": obs0["frame"], "targets": [[0.0] * 12]})
        w1.join(3)

        reply = session.handle("/sim_restarting", {"reason": "simulator_exited_134"})
        self.assertTrue(reply["restarting"])
        self.assertFalse(reply["replay_episode"])
        self.assertIsNone(reply["ended"])
        ended0 = session.handle("/actor/observe", {})
        self.assertTrue(ended0["done"])
        self.assertEqual((ended0["reason"], ended0["episodes_left"]), ("simulator_exited_134", 2))

        def sim_two():
            t = session.handle("/next_task", {"session_id": "sim2"})
            if t.get("shutdown"):
                return
            session.handle("/reset", {"session_id": "sim2"})
            while not session.handle("/infer", {"session_id": "sim2", **observation()}).get("stop"):
                pass

        w2 = Thread(target=sim_two)
        w2.start()
        obs1 = session.handle("/actor/reset", {})
        self.assertEqual((obs1["episode"], obs1["episodes_left"]), (1, 1))
        with session.changed:
            session.finish("done")
        w2.join(3)

    def test_reset_timeout_surfaces_timeout_for_eval_suite(self):
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 5, io.StringIO(),
                          timeout=5, reset_timeout=0.15, episodes=2)
        session.handle("/next_task", {})
        session.handle("/reset", {})
        worker = Thread(target=lambda: session.handle("/infer", observation()))
        worker.start()
        session.handle("/actor/observe", {})
        # Simulator accepts stop=True on /infer and never calls /next_task again (deadlocked).
        with self.assertRaises(TimeoutError):
            session.handle("/actor/reset", {})
        with session.changed:
            session.finish("done")
        worker.join(3)

    def test_sim_supervisor_replays_four_stalled_garment_changes(self):
        pool = {
            "pant_short": ["Pant_Short_Seen_0"],
            "pant_long": ["Pant_Long_Seen_0"],
        }
        categories = ["pant_short", "pant_long", "pant_short", "pant_long", "pant_short"]
        session = Session("Pant_Short_Seen_0", "pant_short", 0, 1, io.StringIO(),
                          timeout=8, episodes=len(categories), practice_pool=pool, seed_base=100)
        with TemporaryDirectory() as tmpdir, server_for(session, 0) as server:
            tmp = Path(tmpdir)
            fake_sim = tmp / "fake_sim.py"
            fake_sim.write_text(
                "import json, os, sys, time\n"
                "from pathlib import Path\n"
                "from urllib.request import Request, urlopen\n"
                "url = sys.argv[1]\n"
                "directory = Path(sys.argv[2])\n"
                "sid = str(os.getpid())\n"
                "def post(p, b):\n"
                "    req = Request(url + p, json.dumps({'session_id': sid, **b}).encode(), {'Content-Type': 'application/json'})\n"
                "    with urlopen(req, timeout=5) as r: return json.load(r)\n"
                "pixel = {'base64': 'AP8A', 'dtype': 'uint8', 'shape': [1, 1, 3]}\n"
                "obs = {'observation.state': [0.0]*12, 'check_status': [True], "
                "'observation.images.top_rgb': pixel, 'observation.images.left_rgb': pixel, 'observation.images.right_rgb': pixel}\n"
                "post('/launch_config', {})\n"
                "while True:\n"
                "    task = post('/next_task', {})\n"
                "    if task.get('shutdown'): break\n"
                "    if task['ep_idx'] > 0:\n"
                "        marker = directory / str(task['ep_idx'])\n"
                "        if not marker.exists():\n"
                "            marker.write_text(json.dumps(task))\n"
                "            time.sleep(60)\n"
                "        assert json.loads(marker.read_text()) == task, 'restart changed the placement'\n"
                "    post('/reset', {})\n"
                "    while not post('/infer', obs).get('stop'): pass\n"
            )
            listener = Thread(target=server.serve_forever)
            listener.start()
            sup_rc = []
            sup = Thread(
                target=lambda: sup_rc.append(
                    supervise(
                        server.simulator_url,
                        [sys.executable, str(fake_sim), server.simulator_url, str(tmp)],
                        tmp / "sim.log",
                        reset_stall_s=0.35,
                        boot_stall_s=5.0,
                        poll_interval=0.08,
                    )
                )
            )
            sup.start()
            robot = Robot(f"http://127.0.0.1:{server.server_port}")
            try:
                for episode, category in enumerate(categories):
                    obs = robot.reset(category=category) if episode else robot.observe()
                    self.assertEqual((obs["episode"], obs["practice_category"]), (episode, category))
                    self.assertEqual(obs["episodes_left"], len(categories) - episode - 1)
                    self.assertEqual(robot.submit(obs["frame"], [[0] * 12])["reason"], "budget")
                self.assertEqual(session.ended, "budget")
            finally:
                with session.changed:
                    session.finish("done")
                sup.join(8)
                server.shutdown()
                listener.join(5)
            self.assertEqual(sup_rc, [0])
            self.assertEqual((tmp / "sim.log").read_text().count("restarting simulator (1/3)"), 4)


class FoldChecksTest(unittest.TestCase):
    """The scorer's per-condition feedback reaches the actor only when practice opts in."""

    def run_episode(self, **kwargs):
        session = Session("trousers", "pant_long", 7, 5, io.StringIO(), timeout=3, episodes=2, **kwargs)

        def simulate():
            session.handle("/next_task", {})
            session.handle("/reset", {})
            first = {**observation(), "check_status": [True, False, False], "check_distances": [0.5, 1.5, 2.0]}
            session.handle("/infer", first)
            later = {**observation(), "check_status": [True, True, False], "check_distances": [0.4, 0.9, 1.2]}
            session.handle("/infer", later)
            session.handle("/update_check_status", {"check_status": [True, True, True],
                                                    "check_distances": [0.4, 0.9, 0.7]})

        worker = Thread(target=simulate)
        worker.start()
        frame = session.handle("/actor/observe", {})
        session.handle("/actor/submit", {"frame": frame["frame"], "targets": [[0]*12]})
        mid = session.handle("/actor/observe", {})
        session.handle("/actor/submit", {"frame": mid["frame"], "targets": [[0]*12]})
        worker.join(4)
        end = session.handle("/actor/observe", {})
        return frame, mid, end, session.handle("/actor/history", {})["episodes"]

    def test_long_trousers_fold_on_the_official_four_conditions(self):
        session = Session("trousers", "pant_long", 7, 5, io.StringIO(), timeout=3, episodes=2, expose_checks=True)

        def simulate():
            session.handle("/next_task", {})
            session.handle("/reset", {})
            flat = {**observation(), "check_status": [0, 1, 1, 0, 1, 0, 0], "check_distances": [3, 1.4, 1.4, 3, .5, 2, 2]}
            session.handle("/infer", flat)
            folded = {**observation(), "check_status": [1, 1, 1, 1, 1, 0, 1],
                      "check_distances": [.9, 1.2, 1.1, .8, .5, 1.3, .7]}
            self.stop = session.handle("/infer", folded)

        worker = Thread(target=simulate)
        worker.start()
        frame = session.handle("/actor/observe", {})
        self.assertEqual(frame["fold_checks"]["passed"], [False, True, True, False])
        session.handle("/actor/submit", {"frame": frame["frame"], "targets": [[0]*12]})
        worker.join(4)
        end = session.handle("/actor/observe", {})
        self.assertEqual(self.stop, {"stop": True})
        self.assertEqual(end["reason"], "success")
        self.assertEqual(end["fold_checks"]["distances"], [.9, 1.2, 1.1, .8])
        self.assertEqual(session.handle("/actor/history", {})["episodes"][0]["checks_passed"], [True] * 4)
        # The Dev report reads the last reading after the episode has ended.
        self.assertIsNone(session.checks)
        self.assertEqual(session.final_checks["distances"], [.9, 1.2, 1.1, .8])

    def test_practice_sees_checks_on_every_frame_and_in_history(self):
        frame, mid, end, history = self.run_episode(expose_checks=True)
        self.assertEqual(frame["fold_checks"], {"passed": [True, False, False], "distances": [0.5, 1.5, 2.0],
                                                "scored_step": 0})
        self.assertEqual(mid["fold_checks"]["passed"], [True, True, False])
        self.assertEqual(end["reason"], "success")
        self.assertEqual(end["fold_checks"], {"passed": [True, True, True], "distances": [0.4, 0.9, 0.7],
                                              "scored_step": 2})
        self.assertEqual(history[0]["checks_passed"], [True, True, True])

    def test_evaluation_never_sees_checks(self):
        frame, mid, end, history = self.run_episode()
        self.assertEqual(end["reason"], "success")
        for seen in (frame, mid, end, history[0]):
            self.assertFalse({"fold_checks", "checks_passed", "check_status", "check_distances"} & set(seen))


class ScoredStepTest(unittest.TestCase):
    def test_scoring_steps(self):
        from foldkit.bridge import scored_step
        self.assertEqual([scored_step(s) for s in (0, 28, 29, 30, 58, 59, 88, 89, 599)],
                         [0, 0, 29, 29, 29, 59, 59, 89, 599])


class EffortTest(unittest.TestCase):
    """Joint torque is not in the official observation, so only diagnosis sessions carry it."""

    def first_frame(self, **kwargs):
        session = Session("shirt", "top_long", 7, 5, io.StringIO(), timeout=3, **kwargs)
        session.handle("/next_task", {})
        worker = Thread(target=lambda: session.handle("/infer", {**observation(), "joint_effort": [0.1]*12}))
        worker.start()
        frame = session.handle("/actor/observe", {})
        with session.changed:
            session.finish("done")
        worker.join(4)
        return frame

    def test_effort_is_absent_unless_asked_for(self):
        self.assertNotIn("effort", self.first_frame())
        self.assertEqual(self.first_frame(expose_effort=True)["effort"], [0.1]*12)


class DemosAndTrialTest(unittest.TestCase):
    POOL = {"pant_long": ["Trousers_A", "Trousers_B"], "top_long": ["Shirt_A"]}
    DEMOS = {"pant_long": {"Trousers_B": [{"pose": [1, 2, 3, 0, 0, 0.5], "actions": [[0.25]*12]*3}]},
             "pant_short": {"Unused": []}}

    def serve(self, body, episodes=3, budget=4, **kwargs):
        session = Session("Trousers_A", "pant_long", 0, budget, io.StringIO(), timeout=5, episodes=episodes,
                          practice_pool=self.POOL, expose_checks=True, **kwargs)
        with server_for(session, 0) as server:
            listener = Thread(target=server.serve_forever)
            listener.start()
            simulator = Robot(server.simulator_url)
            tasks = []

            def simulate():
                while True:
                    task = simulator._post("/next_task", {})
                    if task.get("shutdown"):
                        return
                    tasks.append(task)
                    simulator._post("/reset", {"placement_error": None})
                    sample = {**observation(), "check_distances": [1.0],
                              "top_depth": {"base64": "6AM=", "dtype": "uint16", "shape": [1, 1]}}
                    while not simulator._post("/infer", sample).get("stop"):
                        pass

            worker = Thread(target=simulate)
            worker.start()
            try:
                return body(Robot(f"http://127.0.0.1:{server.server_port}"), tasks)
            finally:
                with session.changed:
                    session.finish("done")
                worker.join(5)
                server.shutdown()
                listener.join(5)

    def test_review_replay_keeps_terminal_score_separate_from_last_frame(self):
        session = Session("Trousers_A", "pant_long", 0, 60, io.StringIO(), timeout=3,
                          practice_pool=self.POOL, expose_checks=True)
        robot = Robot()
        robot._post = session.handle
        session.handle("/next_task", {})
        session.handle("/reset", {"placement_error": None})
        sample = {**observation(), "check_status": [False], "check_distances": [2.0],
                  "top_depth": {"base64": "6AM=", "dtype": "uint16", "shape": [1, 1]}}

        def simulate():
            for _ in range(30):
                session.handle("/infer", sample)
            session.handle("/update_check_status", {"check_status": [True], "check_distances": [0.8],
                                                    "observation.state": [0.] * 12})

        runner = Thread(target=simulate)
        runner.start()
        try:
            obs = robot.observe()
            robot.record_review()
            robot.submit(obs["frame"], [obs["joints"]] * 30)
            summary = robot.review(0)
            self.assertEqual([s["scored_step"] for s in summary["scores"]], [0, 29, 30])
            self.assertEqual(summary["last_frame_step"], 29)
            captured = robot.review(0, 29)
            self.assertEqual(captured["fold_checks"]["distances"], [2.0])
            self.assertEqual(summary["scores"][-1]["distances"], [0.8])
            self.assertEqual(robot.depth(captured).tolist(), [[1.0]])
            self.assertEqual(robot.rgb(captured, "right").tolist(), [[[0, 255, 0]]])
            with self.assertRaisesRegex(ValueError, "no recorded"):
                robot.review(0, 30)
        finally:
            runner.join(4)
            if session.review_dir is not None:
                session.review_dir.cleanup()
        for pool, checks in ((None, False), (None, True), (self.POOL, False)):
            held_out = Session("Trousers_A", "pant_long", 0, 60, io.StringIO(),
                               practice_pool=pool, expose_checks=checks)
            with self.assertRaisesRegex(ValueError, "only in Train"):
                held_out.handle("/actor/review", {"episode": 0, "record": True})

    def test_demo_start_and_rows(self):
        def body(robot, tasks):
            robot.observe()
            spec = robot.spec()
            self.assertEqual(spec["demos"], {"pant_long": [[], [3]]})
            self.assertNotIn("Trousers_B", json.dumps(spec))
            with self.assertRaisesRegex(RuntimeError, "no such demonstration"):
                robot.reset(category="pant_long", garment_index=0, demo=0)
            with self.assertRaisesRegex(RuntimeError, "no such demonstration"):
                robot.demo("top_long", 0, 0)
            obs = robot.reset(category="pant_long", garment_index=1, demo=0)
            self.assertEqual((obs["practice_garment_index"], obs["practice_demo"]), (1, 0))
            self.assertEqual((tasks[-1]["garment_name"], tasks[-1]["initial_pose"]),
                             ("Trousers_B", [1, 2, 3, 0, 0, 0.5]))
            self.assertNotIn("reseed_garment_rng", tasks[-1])
            rows = robot.demo("pant_long", 1, 0)
            self.assertEqual(rows, [[0.25]*12]*3)
            robot.submit(obs["frame"], rows)
            after = robot.reset()
            self.assertNotIn("practice_demo", after)
            self.assertNotIn("initial_pose", tasks[-1])
            self.assertEqual(robot.history()[-1]["demo"], 0)
        self.serve(body, demos=self.DEMOS)

    def test_sessions_without_demos_say_so(self):
        def body(robot, tasks):
            robot.observe()
            self.assertNotIn("demos", robot.spec())
            with self.assertRaisesRegex(RuntimeError, "no such demonstration"):
                robot.reset(demo=0)
        self.serve(body)

    def test_trial_runs_the_module_and_reports(self):
        def body(robot, tasks):
            with TemporaryDirectory() as tmp:
                package = Path(tmp, "trialwork")
                package.mkdir()
                (package / "__init__.py").write_text("")
                (package / "fold.py").write_text(
                    "from foldkit import Robot\nr = Robot()\nobs = r.observe()\n"
                    "while not obs.get('done'):\n    obs = r.submit(obs['frame'], [obs['joints']] * 2)\n"
                    "print('finished', obs['reason'])\n")
                old = os.environ.get("PYTHONPATH")
                os.environ["PYTHONPATH"] = os.pathsep.join([tmp, str(Path(__file__).resolve().parents[1])])
                try:
                    sheet = Path(tmp, "scratch", "trial.png")
                    first = robot.trial(module="trialwork.fold", montage=sheet, review=True)
                    self.assertEqual(first["review"]["last_frame_step"], 4)
                    self.assertEqual(first["review"]["scores"], [first["fold_checks"]])
                    captured = robot.review(first["episode"], 3)
                    self.assertEqual(captured["step"], 3)
                    for camera in ("top", "left", "right"):
                        self.assertEqual(robot.rgb(captured, camera).tolist(), [[[0, 255, 0]]])
                    self.assertEqual(robot.depth(captured).tolist(), [[1.0]])
                    with self.assertRaisesRegex(RuntimeError, "no recorded"):
                        robot.review(first["episode"], 5)
                    second = robot.trial(category="top_long", module="trialwork.fold")
                    with self.assertRaisesRegex(RuntimeError, "different episode"):
                        robot.review(first["episode"], 0)
                    with self.assertRaisesRegex(RuntimeError, "not enabled"):
                        robot.review(second["episode"])
                finally:
                    if old is None:
                        del os.environ["PYTHONPATH"]
                    else:
                        os.environ["PYTHONPATH"] = old
                self.assertEqual((first["reason"], first["steps"], first["returncode"], first["episode"]),
                                 ("budget", 4, 0, 0))
                self.assertEqual(first["episodes_left"], 2)
                self.assertEqual(second["episodes_left"], 1)
                self.assertIn("finished budget", first["stdout"])
                self.assertEqual(first["fold_checks"]["scored_step"], 0)
                self.assertTrue(sheet.read_bytes().startswith(b"\x89PNG"))
                self.assertEqual((second["episode"], second["practice_category"], second["reason"]),
                                 (1, "top_long", "budget"))
                self.assertEqual([row["reason"] for row in robot.history()], ["budget", "budget"])
        self.serve(body)

    def test_compare_runs_pinned_commits_on_matched_then_fresh_train_starts(self):
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp, "actor")
            prepare = Path(__file__).resolve().parents[1] / "scripts/prepare-actor.sh"
            subprocess.run(["bash", str(prepare), str(workspace)], check=True)
            work = workspace / "work"
            policy = ("from foldkit import Robot\nr = Robot()\nobs = r.observe()\n"
                      "r.submit(obs['frame'], [obs['joints']])\n")
            commits = []
            for label in ("old", "new"):
                (work / "fold.py").write_text(policy + f"print('{label}')\n")
                subprocess.run(["git", "add", "fold.py"], cwd=work, check=True)
                subprocess.run(["git", "commit", "-qm", label], cwd=work, check=True)
                commits.append(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip())
            (work / "fold.py").write_text("raise AssertionError('ran the live draft')")

            def compare(robot, tasks):
                robot.observe()  # wait for the initial placement before requesting a fresh one
                obs = robot.reset(category="pant_long", garment_index=0)
                self.assertEqual(obs["episode"], 1)
                args = dict(category="pant_long", garment_index=0, pairs=2, fresh=1)
                with self.assertRaisesRegex(ValueError, "available"):
                    list(robot.compare(*commits, **{**args, "pairs": 3}))
                rows = list(robot.compare("HEAD~1", "HEAD", **args))
                self.assertEqual([r["role"] for r in rows], ["baseline", "candidate"] * 2 + ["fresh"])
                self.assertEqual([r["start_index"] for r in rows], [1, 1, 2, 2, 3])
                self.assertEqual([r["revision"] for r in rows], commits * 2 + [commits[1]])
                self.assertEqual([r["stdout"].strip() for r in rows], ["old", "new"] * 2 + ["new"])
                self.assertTrue(all(r["returncode"] == 0 and r["steps"] == 1 for r in rows))
                self.assertEqual([r["episodes_left"] for r in rows], [4, 3, 2, 1, 0])
                self.assertEqual([t["seed"] for t in tasks], [100, 101, 101, 102, 102, 103])
                digests = [r["code"] for r in robot.history()]
                self.assertIsNone(digests.pop(0))
                self.assertIsNotNone(digests[0])
                self.assertNotEqual(digests[0], digests[1])
                self.assertEqual(digests, digests[:2] * 2 + [digests[1]])

            with chdir(workspace):
                archived = Path(tmp, "archive")
                self.serve(compare, budget=1, episodes=6, work_dir=work, experience=archived,
                           verified_snapshots=Path(tmp, "verified"))

                def replay(robot, tasks):
                    records = robot.dataset(revision=commits[0])
                    self.assertEqual(len(records), 2)
                    self.assertEqual(robot.depth(records[0].frame(0)).tolist(), [[1.]])
                    self.assertEqual(len(records[0].motion()["commands"]), 1)
                    pairs = list(robot.regression(*commits, records[:1]))
                    self.assertEqual(pairs[0]["baseline"]["stdout"].strip(), "old")
                    self.assertEqual(pairs[0]["candidate"]["stdout"].strip(), "new")
                    self.assertEqual([t["seed"] for t in tasks], [100, 101, 101])

                self.serve(replay, budget=1, episodes=3, work_dir=work, prior_experience=archived,
                           experience=Path(tmp, "next"), verified_snapshots=Path(tmp, "verified"))

    def test_early_return_releases_trial_and_preserves_remaining_steps(self):
        from foldkit.work_guard import SnapshotStore, control_digest
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp, "actor")
            prepare = Path(__file__).resolve().parents[1] / "scripts/prepare-actor.sh"
            subprocess.run(["bash", str(prepare), str(workspace)], check=True)
            work = workspace / "work"
            source = "from foldkit import Robot\nr = Robot()\no = r.observe()\nr.submit(o['frame'], [o['joints']])\n"
            (work / "fold.py").write_text(source)
            subprocess.run(["git", "add", "fold.py"], cwd=work, check=True)
            subprocess.run(["git", "commit", "-qm", "partial fold"], cwd=work, check=True)
            draft = "print('live policy')\n"
            (work / "fold.py").write_text(draft)
            verified = Path(tmp, "verified")

            def body(robot, tasks):
                # Run an independent client while the first policy owns the frame.
                with robot._trial_connection(robot.observe()["frame"], None, 30) as running:
                    with self.assertRaisesRegex(RuntimeError, "already running"):
                        robot.trial(revision="HEAD", category="top_long")
                    with self.assertRaisesRegex(RuntimeError, "already running"):
                        robot.reset()
                    self.assertEqual(running.observe()["episode"], 0)

                row = robot.trial(revision="HEAD")
                self.assertEqual((row["reason"], row["returncode"], row["steps"]), ("not_finished", 0, 1))
                self.assertEqual(list((workspace / "scratch").glob("policy-*")), [])
                with self.assertRaisesRegex(RuntimeError, "has ended"):
                    running.observe()
                obs = robot.observe()
                self.assertNotIn("trial_active", obs)
                self.assertEqual(robot.submit(obs["frame"], [obs["joints"]])["reason"], "budget")
                self.assertEqual(len(tasks), 1)

            with chdir(workspace):
                self.serve(body, budget=2, episodes=1, work_dir=work, verified_snapshots=verified)
            self.assertEqual([r["digest"] for r in SnapshotStore(verified).load_records()],
                             [control_digest({"fold.py": code.encode()}) for code in (source, draft)])

    def test_revision_trial_direct_http_submit_records_checkout_not_live_draft(self):
        from foldkit.work_guard import SnapshotStore, control_digest
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp, "actor")
            prepare = Path(__file__).resolve().parents[1] / "scripts/prepare-actor.sh"
            subprocess.run(["bash", str(prepare), str(workspace)], check=True)
            (workspace / "session.json").write_text(json.dumps({"deadline_unix": time.time() + 1200.0}))
            work = workspace / "work"
            # Revision A submits directly over HTTP and omits any practice_checkout field.
            rev_a_code = (
                "import json, os\n"
                "from urllib.request import Request, urlopen\n"
                "url = os.environ['LAUNDRY_URL'].rstrip('/')\n"
                "def post(path, body):\n"
                "    req = Request(url + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})\n"
                "    with urlopen(req, timeout=10) as resp:\n"
                "        return json.load(resp)\n"
                "obs = post('/actor/observe', {})\n"
                "post('/actor/submit', {'frame': obs['frame'], 'targets': [obs['joints']]})\n"
                "print('ran A directly')\n"
            )
            (work / "fold.py").write_text(rev_a_code)
            subprocess.run(["git", "add", "fold.py"], cwd=work, check=True)
            subprocess.run(["git", "commit", "-qm", "rev A"], cwd=work, check=True)
            rev_a = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip()
            digest_a = control_digest({"fold.py": rev_a_code.encode()})

            # Untested draft B lives in work/ while revision A runs.
            draft_b_code = "raise AssertionError('draft B never ran')\n"
            (work / "fold.py").write_text(draft_b_code)
            digest_b = control_digest({"fold.py": draft_b_code.encode()})
            verified = Path(tmp, "verified")

            def body(robot, tasks):
                row = robot.trial(revision=rev_a, category="pant_long", garment_index=0)
                self.assertEqual(row["revision"], rev_a)
                self.assertEqual(row["stdout"].strip(), "ran A directly")
                self.assertEqual(row["steps"], 1)
                self.assertEqual(row["episodes_left"], 0)
                self.assertGreater(row["session_seconds_left"], 1100.0)
                self.assertEqual([h["code"] for h in robot.history()], [None, digest_a[:10]])

            # Run from inside work/ to verify subdirectory lookup too.
            with chdir(work):
                self.serve(body, budget=1, episodes=2, work_dir=work, verified_snapshots=verified)

            store = SnapshotStore(verified)
            recorded = [rec["digest"] for rec in store.load_records()]
            self.assertEqual(recorded, [digest_a])
            self.assertNotIn(digest_b, recorded)
            enforce = store.enforce(work, commit=False)
            self.assertEqual(enforce["status"], "reverted_untested")
            self.assertEqual((work / "fold.py").read_text(), rev_a_code)
