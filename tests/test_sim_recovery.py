import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from foldkit.bridge import Session
from foldkit.sim_supervisor import supervise
from tests.test_bridge import observation


class RecoveryTest(unittest.TestCase):
    def run_watchdog(self, polls):
        # Each (return code, health) pair represents one poll of the process and
        # the private bridge endpoint. A healthy episode can fit between polls.
        health_updates = iter(health for _, health in polls)
        requests = []

        def post(url, path, body=None):
            if path == "/sim_health":
                return next(health_updates)
            requests.append((path, body["reason"]))
            return {}

        with TemporaryDirectory() as tmp, patch("foldkit.sim_supervisor._post", post), \
                patch("foldkit.sim_supervisor._kill_proc_group"), \
                patch("foldkit.sim_supervisor.subprocess.Popen") as launch:
            launch.return_value.poll.side_effect = [code for code, _ in polls]
            result = supervise("test", ["sim"], Path(tmp) / "sim.log", boot_stall_s=0,
                               poll_interval=0)
        return result, requests

    def test_four_recoverable_garment_stalls_can_all_restart(self):
        stalls = [(None, {"episode": episode, "last_usable_episode": episode - 1,
                          "connected": True, "awaiting_first_frame_s": 120})
                  for episode in (4, 12, 14, 19)]
        result, requests = self.run_watchdog(stalls + [(0, {"ended": "success"})])
        self.assertEqual(result, 0)
        self.assertEqual(requests, [("/sim_restarting", "simulator_reset_stall_120s")] * 4)

    def test_repeated_stalls_before_the_first_frame_exhaust_three_restarts(self):
        stall = {"episode": 4, "last_usable_episode": 3, "connected": True,
                 "awaiting_first_frame_s": 120}
        result, requests = self.run_watchdog([(None, stall)] * 4)
        self.assertEqual(result, 1)
        self.assertEqual(requests, [("/sim_restarting", "simulator_reset_stall_120s")] * 3
                         + [("/sim_exited", "simulator_reset_stall_120s")])

    def test_bridge_requested_restarts_are_immediate_bounded_and_keep_the_cause(self):
        reason = "simulator_invalid_placement"
        health = {"episode": 2, "last_usable_episode": 1, "connected": True,
                  "restart_requested": reason}
        # An invalid process may have exited normally after /next_task.
        result, requests = self.run_watchdog([(rc, health) for rc in (None, 0, 134, None)])
        self.assertEqual(result, 1)
        self.assertEqual(requests, [("/sim_restarting", reason)] * 3 + [("/sim_exited", reason)])

    def test_crashes_in_successive_starts_without_a_usable_episode_are_bounded(self):
        crashes = [(134, {"episode": episode, "last_usable_episode": 3, "connected": True})
                   for episode in range(4, 8)]
        result, requests = self.run_watchdog(crashes)
        self.assertEqual(result, 1)
        self.assertEqual(requests, [("/sim_restarting", "simulator_exited_134")] * 3
                         + [("/sim_exited", "simulator_exited_134")])

    def test_replacement_stuck_at_boot_after_mid_episode_crash_has_a_deadline(self):
        health = {"episode": 4, "last_usable_episode": 3, "started": True, "connected": True}
        boot = {**health, "restarting": False, "connected": False}
        result, requests = self.run_watchdog([(134, health)] + [(None, boot)] * 3)
        self.assertEqual(result, 1)
        self.assertEqual(requests, [("/sim_restarting", "simulator_exited_134"),
                                    ("/sim_restarting", "simulator_boot_stall_0s"),
                                    ("/sim_restarting", "simulator_boot_stall_0s"),
                                    ("/sim_exited", "simulator_boot_stall_0s")])

    def test_bridge_remembers_completed_work_and_marks_lost_connection(self):
        session = Session("trousers", "pant_long", 1, 600, io.StringIO(), episodes=3)
        session.handle("/next_task", {})
        health = session.handle("/sim_health", {})
        self.assertTrue(health["connected"])
        self.assertEqual(health["last_usable_episode"], -1)
        frame = {**observation(), "check_status": [1, 1, 1, 1, 0, 0, 0]}
        self.assertTrue(session.handle("/infer", frame)["stop"])
        session.next_wanted = True
        session.handle("/next_task", {})
        session.handle("/sim_restarting", {"reason": "simulator_reset_stall_120s"})
        health = session.handle("/sim_health", {})
        self.assertFalse(health["connected"])
        self.assertEqual(health["last_usable_episode"], 0)

    def test_unstable_physics_is_usable_feedback_only_after_a_valid_observation(self):
        session = Session("trousers", "pant_long", 1, 600, io.StringIO(), timeout=2, episodes=3)
        unstable_frame = {**observation(), "observation.state": [float("nan")] * 12}
        session.handle("/next_task", {})
        self.assertTrue(session.handle("/infer", unstable_frame)["stop"])
        self.assertEqual(session.handle("/sim_health", {})["last_usable_episode"], -1)
        session.next_wanted = True
        session.handle("/next_task", {})
        with ThreadPoolExecutor(1) as workers:
            first = workers.submit(session.handle, "/infer", observation())
            frame = session.handle("/actor/observe", {})
            session.handle("/actor/submit", {"frame": frame["frame"], "targets": [[0] * 12]})
            self.assertEqual(first.result(timeout=1)["actions"], [0] * 12)
        self.assertTrue(session.handle("/infer", unstable_frame)["stop"])
        self.assertEqual(session.handle("/sim_health", {})["last_usable_episode"], 1)

    def test_dead_simulator_does_not_wait_for_the_replacements_action(self):
        session = Session("shorts", "pant_short", 1, 600, io.StringIO(), timeout=2, episodes=3)
        session.handle("/next_task", {})
        with ThreadPoolExecutor(1) as workers:
            old = workers.submit(session.handle, "/infer", observation())
            session.handle("/actor/observe", {})
            replay = session.handle("/sim_restarting", {"reason": "simulator_exited_134"})
            self.assertTrue(replay["replay_episode"])
            self.assertEqual(old.result(timeout=1), {"stop": True})
            self.assertEqual(session.handle("/next_task", {})["ep_idx"], 0)
            new = workers.submit(session.handle, "/infer", observation())
            frame = session.handle("/actor/observe", {})
            session.handle("/actor/submit", {"frame": frame["frame"], "targets": [[0] * 12]})
            self.assertEqual(new.result(timeout=1)["actions"], [0] * 12)

    def test_dead_simulator_cannot_claim_the_next_task_while_the_actor_is_thinking(self):
        session = Session("trousers", "pant_long", 1, 600, io.StringIO(), timeout=2, episodes=3)
        session.handle("/next_task", {})
        session.handle("/infer", {**observation(), "check_status": [1, 1, 1, 1, 0, 0, 0]})
        session.handle("/sim_restarting", {"reason": "simulator_exited_134"})
        with ThreadPoolExecutor(1) as workers:
            old = workers.submit(session.handle, "/next_task", {"session_id": "replacement"})
            with session.changed:
                self.assertTrue(session.changed.wait_for(lambda: session.session == "replacement", 1))
            session.handle("/sim_restarting", {"reason": "simulator_exited_134"})
            self.assertEqual(old.result(timeout=1), {"shutdown": True})
        self.assertEqual(session.episode, 0)
