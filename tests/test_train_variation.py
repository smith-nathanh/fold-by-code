"""Exercise both sides of the Train-only reset protocol without an Isaac host."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from foldkit import Robot
from foldkit.bridge import Session
from foldkit.experience import Dataset, Episode
from foldkit.train_accounting import _log_identity
from foldkit.train_garment import TrainGarments
from foldkit.train_variation import draw, geometry_id
from tests.test_bridge import observation


KIND = "top_short"
NAMES = [f"Top_Short_Seen_{i}" for i in range(5)]
POOL = {KIND: NAMES}
POSE = [.01, .02, .67, 1., 2., 3.]


def practice(mode="shape", **kwargs):
    session = Session(NAMES[0], KIND, 0, 1, io.StringIO(), episodes=9,
                      train_variation=mode, practice_pool=POOL, expose_checks=True, **kwargs)
    session._wait_for_reset = lambda wanted, data: {}
    return session


def run_one(session):
    task = dict(session.handle("/next_task", {}))
    session.handle("/reset", dict(train_variant=task.get("train_variant"), placement_error=None,
                                  garment_info={"object_initial_pose": {"Garment": POSE}}))
    session.pending.append([0.] * 12)
    for _ in range(2):
        session.handle("/infer", observation())
    return task


class GuardedResetTest(unittest.TestCase):
    def test_invalid_placement_replays_same_task_before_any_actor_observation(self):
        session = practice()
        task = dict(session.handle("/next_task", {}))
        self.assertTrue(task["check_placement"])
        receipt = dict(train_variant=task["train_variant"], placement_error="outside_workspace")
        self.assertEqual(session.handle("/reset", receipt), {"stop": True})
        # The upstream loop ignores /reset's result and continues posting.
        for path in ("/infer", "/update_check_status", "/reset"):
            self.assertEqual(session.handle(path, observation()), {"stop": True})
        self.assertEqual(session.handle("/next_task", {}), {"shutdown": True})
        self.assertIsNone(session.frame)
        self.assertFalse(session.trace.scores)
        self.assertEqual(session.history, [])
        self.assertEqual(session.steps, 0)
        self.assertNotIn('"progress"', session.log.getvalue())
        self.assertIn('"outside_workspace"', session.log.getvalue())
        reason = session.handle("/sim_health", {})["restart_requested"]
        self.assertEqual(reason, "simulator_invalid_placement")
        self.assertTrue(session.handle("/sim_restarting", {"reason": reason})["replay_episode"])
        self.assertIsNone(session.handle("/sim_health", {})["restart_requested"])
        self.assertEqual(run_one(session), task)
        self.assertEqual((session.episode, session.start_index, session.start_attempt), (0, 0, 0))
        self.assertEqual([(x["steps"], x["reason"]) for x in session.history], [(1, "budget")])
        self.assertEqual(session.practice_seed_step, 1)

    def test_no_unchecked_frame_on_missing_or_skipped_clean_reset(self):
        for skipped in (False, True):
            session = practice("off")
            self.assertTrue(session.handle("/next_task", {})["check_placement"])
            if not skipped:
                session.handle("/reset", {})
            self.assertEqual(session.handle("/infer", observation()), {"stop": True})
            self.assertEqual(session.restart_requested, "simulator_invalid_placement")
            self.assertIsNone(session.last_observation)
            self.assertEqual(session.history, [])

    def test_exhausted_recovery_returns_error_without_a_training_record(self):
        with TemporaryDirectory() as tmp:
            session = practice("off", experience=Path(tmp))
            session.handle("/next_task", {})
            session.handle("/reset", {"placement_error": "not_on_table"})
            session.handle("/sim_exited", {"reason": session.restart_requested})
            status = session.handle("/actor/observe", {})
            self.assertEqual(status["reason"], "simulator_invalid_placement")
            self.assertEqual((status["episodes_left"], status["targets_issued"]), (0, 0))
            self.assertFalse(list(Path(tmp).glob("*/meta.json")))

    def test_invalid_frame_zero_is_replayed_without_publishing_or_charging(self):
        session = practice("off")
        task = dict(session.handle("/next_task", {}))
        session.handle("/reset", {"placement_error": None})
        bad = {**observation(), "observation.state": [float("nan")] * 12}
        self.assertEqual(session.handle("/infer", bad), {"stop": True})
        self.assertEqual(session.restart_requested, "simulator_unstable")
        self.assertEqual(session.last_usable_episode, -1)
        self.assertFalse(session.history)
        self.assertNotIn('"progress"', session.log.getvalue())
        self.assertTrue(session.handle("/sim_restarting", {})["replay_episode"])
        self.assertFalse(session.trace.invalid)
        self.assertEqual(run_one(session), task)

    def test_instability_counts_once_and_new_process_serves_the_requested_demo(self):
        for endpoint in ("/infer", "/update_check_status"):
            with self.subTest(endpoint=endpoint), ThreadPoolExecutor(2) as workers:
                session = Session(NAMES[0], KIND, 0, 600, io.StringIO(), episodes=3, timeout=3,
                                  train_variation="shape", practice_pool=POOL, expose_checks=True,
                                  demos={KIND: {NAMES[1]: [dict(pose=POSE, actions=[])]}})
                robot = Robot()
                robot._post = session.handle
                task = session.handle("/next_task", {})
                session.handle("/reset", dict(train_variant=task["train_variant"], placement_error=None))
                sample = {**observation(), "check_status": [False]}
                first = workers.submit(session.handle, "/infer", sample)
                frame = robot.observe()
                session.handle("/actor/submit", {"frame": frame["frame"], "targets": [[0.] * 12] * 3})
                self.assertIn("actions", first.result(timeout=1))
                bad = {**observation(), "observation.state": [0.] * 11 + [4.1]}
                self.assertEqual(session.handle(endpoint, bad), {"stop": True})
                self.assertFalse(session.pending)
                self.assertEqual(session.last_usable_episode, 0)
                self.assertEqual(session.restart_requested, "simulator_unstable")
                self.assertEqual(session.history[0]["checks_passed"], [False])
                self.assertEqual(robot.observe()["reason"], "simulator_unstable")
                reset = workers.submit(robot.reset, garment_index=1, demo=0)
                with session.changed:
                    self.assertTrue(session.changed.wait_for(lambda: session.next_wanted, 1))
                self.assertEqual(session.handle("/next_task", {}), {"shutdown": True})
                self.assertEqual(session.episode, 0)
                reply = session.handle("/sim_restarting", {"reason": session.restart_requested})
                self.assertFalse(reply["replay_episode"])
                demo = dict(session.handle("/next_task", {}))
                self.assertEqual(demo["garment_name"], NAMES[1])
                self.assertEqual(demo["initial_pose"], POSE)
                self.assertNotIn("train_variant", demo)
                self.assertTrue(demo["check_placement"])
                # Even a replacement simulator must pass the placement check.
                session.handle("/reset", {"placement_error": "not_on_table"})
                self.assertFalse(reset.done())
                self.assertTrue(session.handle("/sim_restarting", {})["replay_episode"])
                self.assertEqual(session.handle("/next_task", {}), demo)
                session.handle("/reset", {"placement_error": None})
                final = workers.submit(session.handle, "/infer", sample)
                try:
                    frame = reset.result(timeout=2)
                    self.assertEqual((frame["episode"], frame["start_attempt"], frame["step"]), (1, 0, 0))
                    self.assertNotIn("placement_error", frame)
                    self.assertEqual([(x["steps"], x["reason"]) for x in session.history],
                                     [(1, "simulator_unstable")])
                finally:
                    with session.changed:
                        session.finish("done")
                self.assertEqual(final.result(timeout=1), {"stop": True})

    def test_last_action_bearing_trial_needs_no_replacement(self):
        session = practice("off")
        session.episodes = 1
        session.handle("/next_task", {})
        session.handle("/reset", {"placement_error": None})
        session.pending.append([0.] * 12)
        session.handle("/infer", observation())
        session.handle("/infer", {**observation(), "observation.state": [float("inf")] * 12})
        self.assertEqual(session.ended, "simulator_unstable")
        self.assertIsNone(session.restart_requested)
        self.assertEqual(session.handle("/next_task", {}), {"shutdown": True})


class TrainVariationTest(unittest.TestCase):
    def test_modes_are_bounded_and_share_external_conditions(self):
        for seed in range(100, 125):
            pose = draw("pose", KIND, NAMES[1], seed, POOL)
            shape = draw("shape", KIND, NAMES[1], seed, POOL)
            self.assertEqual(shape, draw("shape", KIND, NAMES[1], seed, {KIND: NAMES[::-1]}))
            for key in ("dx_m", "dy_m", "yaw_deg", "material"):
                self.assertEqual(pose[key], shape[key])
            self.assertLessEqual(abs(pose["yaw_deg"]), 5)
            self.assertLessEqual(max(abs(pose[k]) for k in ("dx_m", "dy_m")), .01)
            self.assertEqual(pose["factors"], {"size": shape["factors"]["size"]})
            self.assertEqual(len(shape["factors"]), 5)
            self.assertTrue(all(.95 <= v <= 1.05 for v in shape["factors"].values()))

    def test_variation_is_opt_in_and_train_only(self):
        clean = practice("off")
        self.assertNotIn("train_variant", clean.task)
        self.assertNotIn("train_variation", clean.handle("/actor/spec", {}))
        for args in ({}, {"practice_pool": {KIND: ["Top_Short_Seen_5"]}},
                     {"practice_pool": {KIND: ["Top_Short_Unseen_0"]}},
                     {"practice_pool": POOL, "seed_base": 9000}):
            with self.assertRaises(ValueError):
                Session(None, KIND, 0, 600, io.StringIO(), train_variation="shape",
                        expose_checks=True, **args)
        for session, request in [(clean, {"variation": "shape"}),
                                 (practice("pose"), {"variation": "shape"}),
                                 (practice(), {"variation": "off", "same_start": True}),
                                 (practice(), {"variation": "off", "practice_start": 0}),
                                 (practice(), {"variation": "shape", "demo": 0})]:
            with self.assertRaises(ValueError):
                session.handle("/actor/reset", request)
            self.assertEqual(session.episode, 0)
        sim = practice()
        sim.handle("/next_task", {})
        with self.assertRaisesRegex(ValueError, "did not confirm"):
            sim.handle("/reset", {})

    def test_same_start_and_clean_controls(self):
        session = practice(demos={KIND: {NAMES[0]: [dict(pose=POSE, actions=[])]}})
        first = run_one(session)
        self.assertIn("train_variant", first)
        robot = Robot()
        robot._post = session.handle
        self.assertEqual(robot.spec()["train_variation"], "shape")
        robot.reset(same_start=True)
        self.assertEqual(run_one(session)["train_variant"], first["train_variant"])
        robot.reset(garment_index=0, variation="off")
        self.assertNotIn("train_variant", run_one(session))
        robot.reset(garment_index=0, variation="pose")
        self.assertEqual(run_one(session)["train_variant"]["mode"], "pose")
        robot.reset(garment_index=0, demo=0)
        demo = run_one(session)
        self.assertNotIn("train_variant", demo)
        self.assertEqual(demo["initial_pose"], POSE)
        robot.reset(garment_index=0)
        fresh = run_one(session)
        self.assertNotEqual(first["train_variant"], fresh["train_variant"])
        ids = [item["placement_id"] for item in session.history]
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(ids[2], ids[4])
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual(len({item["garment_id"] for item in session.history}), 1)
        self.assertEqual(_log_identity(first, POSE)[1], ids[0])

    def test_archived_variant_survives_replay_without_disclosing_names(self):
        with TemporaryDirectory() as folder:
            prior = Path(folder) / "prior"
            first = practice(experience=prior)
            original = run_one(first)
            meta = first.handle("/actor/dataset", {})["episodes"][0]
            self.assertEqual(meta["variation"]["factors"], original["train_variant"]["factors"])
            self.assertNotIn("_Seen_", json.dumps(meta))
            self.assertNotIn("seed", meta)
            self.assertEqual(meta["geometry_id"], geometry_id(NAMES[0]))
            for mode in ("off", "shape"):
                restored = practice(mode, experience=Path(folder) / mode, prior_experience=prior,
                                    seed_base=300)
                run_one(restored)
                request = {"practice_start": meta["id"]}
                if mode == "off":
                    with self.assertRaisesRegex(ValueError, "unavailable"):
                        restored.handle("/actor/reset", request)
                else:
                    restored.handle("/actor/reset", request)
                    replay = run_one(restored)
                    self.assertEqual(replay["train_variant"], original["train_variant"])
                    self.assertEqual(restored.placement_id, meta["placement_id"])

    def test_geometry_split_keeps_all_appearances_and_children_together(self):
        data = Dataset(Episode(dict(category=KIND, garment_id=n, geometry_id=geometry_id(n)), None)
                       for n in NAMES for _ in range(2))
        train, valid = data.split(by="geometry")
        self.assertEqual(sorted([len(train), len(valid)]), [4, 6])
        self.assertEqual({frozenset(ep.meta["garment_id"] for ep in group) for group in (train, valid)},
                         {frozenset(NAMES[:3]), frozenset(NAMES[3:])})

    def test_geometry_split_covers_each_category_with_enough_shapes(self):
        pool = json.loads((Path(__file__).resolve().parents[1] / "splits/train.json").read_text())["garments"]
        data = Dataset(Episode(dict(category=k, geometry_id=geometry_id(n)), None)
                       for k, names in pool.items() for n in names)
        train, valid = data.split(by="geometry")
        self.assertEqual({ep.meta["category"] for ep in valid}, set(pool))
        self.assertEqual({ep.meta["category"] for ep in train}, set(pool))
        self.assertTrue({ep.meta["geometry_id"] for ep in train}.isdisjoint(
            {ep.meta["geometry_id"] for ep in valid}))
        self.assertEqual(len({ep.meta["geometry_id"] for ep in valid}), 4)


class LoaderTest(unittest.TestCase):
    @patch("foldkit.train_garment.park_arms")
    @patch("foldkit.train_garment.write_rest_layer", return_value=[8., 9.])
    def test_rebuild_before_reset_and_revert_to_demo(self, write, _park):
        def original(name, version):
            return SimpleNamespace(asset_path=f"/{name}.usd", visual_usd_paths=[name],
                                   success_distance=[7., 8.])

        loader = SimpleNamespace(load_garment_config=original)
        env = SimpleNamespace(cfg=SimpleNamespace(garment_name=NAMES[0]), garment_loader=loader,
                              get_all_pose=lambda: {"Garment": POSE})
        poses = []
        env.set_all_pose = poses.append

        def switch(name):
            env.cfg.garment_name = name
            cfg = loader.load_garment_config(name, "Release")
            env.object = SimpleNamespace(garment_config=cfg, success_distance=cfg.success_distance)

        env.switch_garment = switch
        adapter = TrainGarments(env)
        self.addCleanup(adapter.folder.cleanup)
        task = practice().task
        variant = task["train_variant"]
        variant["material"] = NAMES[1]
        adapter.select(task)
        self.assertEqual(adapter.place(), variant)
        self.assertEqual(env.object.garment_config.visual_usd_paths, [NAMES[1]])
        self.assertEqual(env.object.success_distance, [8., 9.])
        expected = np.array(POSE)
        expected[[0, 1, 2, 5]] += [variant["dx_m"], variant["dy_m"], .015, variant["yaw_deg"]]
        np.testing.assert_allclose(poses[-1]["Garment"], expected)
        adapter.select(task)
        adapter.place()
        self.assertEqual(poses[0], poses[1])
        write.assert_called_once()
        adapter.select(dict(garment_name=NAMES[0], garment_type=KIND, initial_pose=POSE))
        self.assertIsNone(adapter.place())
        self.assertEqual(env.object.garment_config.asset_path, f"/{NAMES[0]}.usd")
        self.assertEqual(env.object.success_distance, [7., 8.])
        adapter.select(task)
        write.assert_called_once()
        env.object.success_distance = [7., 8.]
        with self.assertRaisesRegex(RuntimeError, "thresholds"):
            adapter.place()
