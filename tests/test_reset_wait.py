import io
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import unittest
from unittest.mock import patch

from foldkit import Robot
from foldkit.bridge import Session
from tests.test_bridge import observation


class ResetWaitTest(unittest.TestCase):
    def test_preflight_waits_across_rejected_first_placement(self):
        session = Session("shirt", "top_long", 0, 10, io.StringIO(), timeout=3,
                          practice_pool={"top_long": ["shirt"]}, expose_checks=True)
        robot = Robot()
        calls = Queue()

        def post(path, body):
            with session.changed:
                if path == "/actor/observe":
                    calls.put(body)
                return session.handle(path, body)

        with ThreadPoolExecutor(2) as workers, patch.object(robot, "_post", post):
            try:
                preflight = workers.submit(robot.observe)
                self.assertTrue(calls.get(timeout=1)["follow_restarts"])
                task = dict(session.handle("/next_task", {}))
                session.handle("/reset", {"placement_error": "outside_workspace"})
                session.handle("/sim_restarting", {"reason": session.restart_requested})
                self.assertTrue(calls.get(timeout=1)["follow_restarts"])
                self.assertEqual(session.handle("/next_task", {}), task)
                session.handle("/reset", {"placement_error": None})
                workers.submit(session.handle, "/infer", observation())
                frame = preflight.result(timeout=1)
                self.assertEqual((frame["episode"], frame["step"]), (0, 0))
                self.assertNotIn("check_placement", frame)
                self.assertFalse(session.history)
            finally:
                with session.changed:
                    session.finish("done")

    def test_reset_follows_restarts_without_selecting_another_start(self):
        pool = {"top_long": ["shirt"], "pant_long": ["trousers"]}
        session = Session("shirt", "top_long", 0, 10, io.StringIO(), timeout=5,
                          episodes=4, practice_pool=pool)
        robot = Robot()
        calls = Queue()

        def post(path, body):
            # Wait until the bridge is actually listening before simulating a stall.
            with session.changed:
                if path in ("/actor/reset", "/actor/observe"):
                    calls.put((path, body))
                return session.handle(path, body)

        with ThreadPoolExecutor(max_workers=2) as workers, patch.object(robot, "_post", post):
            try:
                session.handle("/next_task", {"session_id": "old"})
                first_frame = workers.submit(session.handle, "/infer", observation() | {"session_id": "old"})
                session.handle("/actor/observe", {})
                future = workers.submit(robot.reset, category="pant_long")
                self.assertEqual(calls.get(timeout=2)[0], "/actor/reset")
                self.assertEqual(first_frame.result(timeout=2), {"stop": True})
                task = dict(session.handle("/next_task", {"session_id": "old"}))

                for attempt in range(2):
                    session.handle("/sim_restarting", {"reason": "simulator_reset_stall"})
                    path, body = calls.get(timeout=2)
                    self.assertEqual((path, body["reset_episode"]), ("/actor/observe", 1))
                    sim_id = f"restart-{attempt}"
                    self.assertEqual(task, session.handle("/next_task", {"session_id": sim_id}))

                workers.submit(session.handle, "/infer", observation() | {"session_id": sim_id})
                obs = future.result(timeout=2)
                self.assertEqual((obs["episode"], obs["step"], obs["practice_category"]), (1, 0, "pant_long"))
                self.assertEqual(len(session.history), 1)
                self.assertTrue(calls.empty())
                with self.assertRaisesRegex(ValueError, "superseded"):
                    session.handle("/actor/observe", {"reset_episode": 0})
                with self.assertRaisesRegex(ValueError, "existing reset"):
                    session.handle("/actor/observe", {"reset_episode": 2})
                self.assertEqual(session.episode, 1)
            finally:
                with session.changed:
                    session.finish("done")

    def test_wait_still_expires_if_supervisor_does_not_restart(self):
        session = Session("shirt", "top_long", 0, 10, io.StringIO(), timeout=2,
                          reset_timeout=0.01, episodes=4)
        session.handle("/next_task", {})
        with self.assertRaises(TimeoutError):
            session.handle("/actor/reset", {"follow_restarts": True})
        self.assertEqual(session.episode, 0)
        self.assertEqual(session.history, [])
