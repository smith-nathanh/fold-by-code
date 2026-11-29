Fold the single garment on the table. You have three cameras and two SO-101 arms. Work from this directory. Use Python from the terminal to import the robot client. This example reads a camera frame without moving anything.

```python
from laundry_robot import Robot
r = Robot()
print(r.spec())
obs = r.observe()
if not obs.get("done"):
    print(obs["step"], obs["remaining"], obs["joints"], obs["grippers"])
    r.photo(obs, "top", "top.png")
```

Open the PNG with your image-viewing tool. The other camera names are `left` and `right`. Each points outward from its wrist. The cameras are uncalibrated RGB. A camera read returns the image for the paused observation. You can open another Python process and recover the same frame with `observe()`.

## Observing

The simulator is paused whenever you hold an observation. Thinking, planning and looking cost no steps. `observe()` returns:

| Key | Meaning |
|---|---|
| `frame` | Identifier to pass to `submit` |
| `step`, `remaining` | Steps taken and steps left in the episode |
| `joints` | 12 measured angles in radians, left arm then right. Within each arm: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper |
| `grippers` | Modelled XYZ of each gripper in metres, in that arm's own base frame |
| `images` | The three camera frames, read with `r.photo` |
| `stall_seconds_left` | Time before the simulator gives up waiting for your next submission |
| `session_seconds_left` | Time before your session is stopped |

`r.spec()` returns the fixed facts: the action budget, the longest chunk, joint order and limits, units and frames. The gripper's range is not given; find it by commanding small changes.

## Acting

`next_obs = r.submit(obs["frame"], rows)` sends a list of successive absolute joint targets, one row of 12 radians per step, up to `spec()["max_chunk"]` rows. The simulator runs them all and pauses again. A done response contains the termination reason instead of cameras. Sending `[obs["joints"]]` holds the measured pose for one step.

The joints follow a target with a lag of a few steps, so a row is a command, not a guarantee. Fast motion drags and flings cloth. Build smooth motions from these planners, which compute rows without moving anything:

| Call | Result |
|---|---|
| `r.fk(joints, arm)` | Modelled gripper `position` and 3x3 `orientation` for any 12-angle pose |
| `r.ik_to(joints, arm, [x, y, z])` | One 12-angle target placing that gripper at a position |
| `r.ik(obs, arm, [dx, dy, dz])` | One 12-angle target displacing that gripper, e.g. `[0, 0, 0.01]` for 1 cm up |
| `r.joint_path(start, end, steps)` | Rows easing all joints from one pose to another |
| `r.cartesian_path(joints, {"left": [x, y, z]}, steps)` | Rows carrying one or both grippers in straight lines |

```python
goal = [obs["grippers"]["left"][0] + 0.05, obs["grippers"]["left"][1], 0.06]
rows = r.cartesian_path(obs["joints"], {"left": goal}, 40)
obs = r.submit(obs["frame"], rows + [rows[-1]] * 5)   # hold briefly to settle
```

Planning uses a position-only model of the arm. It preserves both gripper commands and the other arm, and lets wrist orientation change. It knows nothing of the table, the cloth, collisions or lag. Each arm's base frame has z up; work out where x and y point in the camera views with a small move. Use measured joints and cameras to check what actually happened.

You can write, run and revise your own code throughout the episode. Building your own motion and checking functions on top of these calls is expected.

## Success and limits

The fold is judged automatically from six marked points on the garment. Three pairs of points must end close together while two other pairs stay well apart. A compact, flat fold meets this: sleeves folded in, then the body folded in half lengthwise, without bunching the left and right sides together. The judge looks only about once every 50 steps, so hold a finished fold still until the episode ends. A done response with reason `success` means it passed.

The episode ends when `remaining` reaches zero. It also ends if no targets arrive before `stall_seconds_left` runs out, so submit at least every 6 minutes; a one-step hold is enough.

During practice, anything you want available next time can go in `work/`. Choose the names, formats and layout yourself. Each held-out trial gets its own copy. Use only the public Robot interface for sensing and acting.
