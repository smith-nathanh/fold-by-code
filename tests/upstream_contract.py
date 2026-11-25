"""Optional CPU check. Supply LeHome challenge checkout and a Python with numpy."""
import importlib
import io
import json
from pathlib import Path
import sys
from threading import Thread
from types import ModuleType
from tempfile import TemporaryDirectory

import numpy as np

from laundry_robot import Robot
from laundry_robot.bridge import Episode, server_for


def main(root):
    # Upstream package __init__ eagerly loads other policies requiring Isaac/ML.
    # Load its real remote policy, base and registry in isolation.
    package = ModuleType("contract_policies")
    package.__path__ = [str(Path(root) / "scripts/eval_policy")]
    sys.modules[package.__name__] = package
    remote = importlib.import_module("contract_policies.remote_policy").RemotePolicy
    ep = Episode("Top_Long_Seen_0", "top_long", 0, 1, io.StringIO(), timeout=5)
    with server_for(ep, 0) as server:
        listener = Thread(target=server.serve_forever)
        listener.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            policy = remote(remote_url=server.simulator_url)
            assert policy.post("/next_task", {}) == ep.task
            policy.post("/reset", {})
            state = np.arange(12, dtype=np.float32) / 20
            camera = np.full((4, 5, 3), 100, dtype=np.uint8)
            obs = {"observation.state": state, "check_status": np.array([True, False]),
                   "check_distances": np.array([0.125, 0.25])}
            obs.update({f"observation.images.{k}_rgb": camera for k in ("top", "left", "right")})
            result = []

            def simulate():
                result.append(policy.post("/infer", policy.serialize_observation(obs)))
                result.append(policy.post("/next_task", {}))

            worker = Thread(target=simulate)
            worker.start()
            actor = Robot(url)
            frame = actor.observe()
            assert frame["joints"] == state.tolist()
            with TemporaryDirectory() as tmp:
                actor.photo(frame, "left", Path(tmp) / "left.png")
            end = actor.submit(frame["frame"], [frame["joints"]])
            worker.join()
            assert result == [{"actions": state.tolist()}, {"shutdown": True}]
            assert end["reason"] == "budget"
            assert "check_status" not in frame and "check_distances" not in frame
            progress, = (e for e in map(json.loads, ep.log.getvalue().splitlines()) if e["event"] == "progress")
            assert progress["check_status"] == [True, False]
            assert progress["check_distances"] == [0.125, 0.25]
        finally:
            server.shutdown()
            listener.join()
    print("Upstream RemotePolicy serialization and HTTP round trip passed.")


if __name__ == "__main__":
    main(sys.argv[1])
