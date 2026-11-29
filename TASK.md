Fold the single garment on the table. It may be a long-sleeved top, a short-sleeved top, long trousers or shorts; work out which from the cameras. You have three cameras and two SO-101 arms. Work from this directory. Use Python from the terminal to import the robot client. This example reads a camera frame without moving anything.

```python
from laundry_robot import Robot
r = Robot()
print(r.spec())
obs = r.observe()
if not obs.get("done"):
    print(obs["step"], obs["remaining"], obs["joints"], obs["grippers"])
    r.photo(obs, "top", "top.png")
```

Open the PNG with your image-viewing tool. `top` is a fixed overhead camera with a known pose and a depth image. The other camera names are `left` and `right`. Each points outward from its wrist and moves with it. A camera read returns the image for the paused observation. You can open another Python process and recover the same frame with `observe()`.

## Observing

The simulator is paused whenever you hold an observation. Thinking, planning and looking cost no steps. `observe()` returns:

| Key | Meaning |
|---|---|
| `frame` | Identifier to pass to `submit` |
| `step`, `remaining` | Steps taken and steps left in the episode |
| `joints` | 12 measured angles in radians, left arm then right. Within each arm: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper |
| `grippers` | Modelled XYZ, in that arm's own base frame, of the point between each gripper's jaws near the fingertips |
| `grippers_world` | The same positions in the shared world frame |
| `images` | The three camera frames, read with `r.photo` |
| `depth` | The overhead depth image, read with `r.depth` |
| `stall_seconds_left` | Time before the simulator gives up waiting for your next submission |
| `session_seconds_left` | Time before your session is stopped |

`r.spec()` returns the fixed facts: the action budget, the longest chunk, joint order and limits including the gripper's, units, frames, and under `scene` where the arm bases and the overhead camera are.

## Seeing in 3D

There is one world frame in metres with z up. The overhead camera is calibrated in it, so a pixel in the `top` image can be turned into a place to reach for.

| Call | Result |
|---|---|
| `r.depth(obs)` | 480x640 array of metres from the overhead camera along its view axis; 0 means no reading |
| `r.locate(obs, u, v)` | World XYZ of whatever the overhead camera sees at column `u`, row `v` |
| `r.pixel([x, y, z])` | Column and row where a world point appears in the `top` image |
| `r.cloud(obs, stride=4)` | World points for the whole depth image, and the pixel each came from |
| `r.to_base(arm, [x, y, z])` | A world point in that arm's base frame, ready for `ik_to` or `cartesian_path` |
| `r.to_world(arm, [x, y, z])` | The reverse |

```python
spot = r.locate(obs, 250, 300)                     # a point on the cloth, in world metres
above = [spot[0], spot[1], spot[2] + 0.08]
rows = r.cartesian_path(obs["joints"], {"left": r.to_base("left", above)}, 60)
```

The wrist cameras have no depth and no calibration, and their image refreshes only every third step. An arm in the overhead view hides what is under it. To tell the arms apart in the `top` image, look up `r.pixel(obs["grippers_world"]["left"])`.

## Acting

`next_obs = r.submit(obs["frame"], rows)` sends a list of successive absolute joint targets, one row of 12 radians per step, up to `spec()["max_chunk"]` rows. The simulator runs them all and pauses again. A done response contains the termination reason instead of cameras. Sending `[obs["joints"]]` holds the measured pose for one step.

The joints follow a target with a lag of a few steps, so a row is a command, not a guarantee. Fast motion drags and flings cloth. One step is 1/90 s of simulated time and takes roughly a third of a second to run, so a 300-row chunk takes about two minutes. Keep single shell commands well under five minutes.

The gripper is the sixth angle of each arm. Larger angles should open the jaw; confirm with a small test. There is no force or contact signal. To judge a grasp, compare the measured gripper angle with what you commanded, since a jaw closed on cloth stops short, then lift a little and look. Build smooth motions from these planners, which compute rows without moving anything:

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

Planning uses a position-only model of the arm. It preserves both gripper commands and the other arm. It does not control which way the jaws point: wrist orientation falls out of the solution and changes along a path, so check `r.fk(...)["orientation"]` or set the wrist joints yourself. It knows nothing of the table, the cloth, collisions or lag. Use measured joints, the cameras and depth to check what actually happened.

You can write, run and revise your own code throughout the episode. Building your own motion and checking functions on top of these calls is expected.

## Success and limits

A fold is judged automatically from where a few landmarks on the garment end up. It must finish as a flat, compact rectangle. Scrunching or rolling does not count.

| Garment | Fold |
|---|---|
| Top, long or short sleeves | Fold each sleeve inward across the chest so the sleeve ends meet near the middle. Then fold the bottom hem up to the shoulders. Keep the top at full width: the left and right sides must not be gathered together |
| Long trousers | Lay one leg on top of the other. Then fold the ankles up to the waistband, so the trousers end at half length |
| Shorts | Fold in half left to right so one leg lies on the other and the waistband corners meet. Do not shorten them |

When the fold is judged complete the episode ends with a done response whose reason is `success`. A good fold stays in place on its own once you let go of it.

The episode ends when `remaining` reaches zero. It also ends if no targets arrive before `stall_seconds_left` runs out, so submit at least every 6 minutes; a one-step hold is enough.

During practice, anything you want available next time can go in `work/`. Choose the names, formats and layout yourself. Each held-out trial gets its own copy. Use only the public Robot interface for sensing and acting.
