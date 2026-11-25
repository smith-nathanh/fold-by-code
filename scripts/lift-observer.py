"""Run upstream evaluation with private, simulation-measured gripper positions."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.getcwd())
from scripts import eval as evaluator

launch = evaluator.launch_app_from_args


def launch_with_observer(args):
    app = launch(args)
    from scripts.eval_policy.remote_policy import RemotePolicy
    from isaaclab.utils.math import quat_apply
    import torch

    serialize = RemotePolicy.serialize_observation
    output = Path(os.environ["LAUNDRY_LIFT_TRACE"])

    def observe(policy, obs):
        state = {}
        for side in ("left", "right"):
            arm = getattr(policy._env, side + "_arm")
            i = arm.body_names.index("gripper")
            pos = arm.data.body_link_pos_w[:, i]
            quat = arm.data.body_link_quat_w[:, i]
            offset = torch.tensor([[-.0079, -.000218121, -.0981274]], device=pos.device)
            state[side] = (pos + quat_apply(quat, offset))[0].tolist()
        with output.open("a") as f:
            f.write(json.dumps(state) + "\n")
        return serialize(policy, obs)

    RemotePolicy.serialize_observation = observe
    return app


evaluator.launch_app_from_args = launch_with_observer
evaluator.main()
