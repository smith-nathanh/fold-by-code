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
| `episode`, `episodes_left` | Which episode this is, counting from 0, and how many more you may start |
| `joints` | 12 measured angles in radians, left arm then right. Within each arm: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper |
| `grippers` | Modelled XYZ, in that arm's own base frame, of the point between each gripper's jaws near the fingertips |
| `grippers_world` | The same positions in the shared world frame |
| `effort`, `gripper_load` | Torque each joint's motor is applying, in newton metres, in the same order as `joints`. `gripper_load` picks out the two grippers |
| `images` | The three camera frames, read with `r.photo` |
| `depth` | The overhead depth image, read with `r.depth` |
| `stall_seconds_left` | Time before the simulator gives up waiting for your next submission |
| `session_seconds_left` | Time before your session is stopped |

`r.spec()` returns the fixed facts: the action budget per episode, the number of episodes, the longest chunk, joint order and limits including the gripper's, units, frames, and under `scene` where the arm bases and the overhead camera are.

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
| `r.table_height(obs)` | World z of the table top, taken from the depth image |
| `r.wrist_pixel(obs, arm, [x, y, z])` | Column and row where a world point appears in that arm's wrist image for this frame |

```python
spot = r.locate(obs, 250, 300)                     # a point on the cloth, in world metres
above = [spot[0], spot[1], spot[2] + 0.08]
rows = r.cartesian_path(obs["joints"], {"left": r.to_base("left", above)}, 60)
```

The wrist cameras have no depth, and their image refreshes only every third step, so hold still for a few steps before trusting one. An arm in the overhead view hides what is under it. To tell the arms apart in the `top` image, look up `r.pixel(obs["grippers_world"]["left"])`.

## Acting

`next_obs = r.submit(obs["frame"], rows)` sends a list of successive absolute joint targets, one row of 12 radians per step, up to `spec()["max_chunk"]` rows. The simulator runs them all and pauses again. A done response contains the termination reason instead of cameras. Sending `[obs["joints"]]` holds the measured pose for one step.

The joints follow a target with a lag of a few steps, so a row is a command, not a guarantee. Fast motion drags and flings cloth. One step is 1/90 s of simulated time and takes roughly a third of a second to run, so a 300-row chunk takes about two minutes. Keep single shell commands well under five minutes.

The gripper is the sixth angle of each arm. Larger angles should open the jaw; confirm with a small test. There is no contact sensor. Two indirect signs of a grasp are `gripper_load`, the torque the gripper motor is applying, and the gap between the measured gripper angle and the one you commanded. Thin cloth may move either only slightly, so compare against a close on nothing, then lift a little and look.

A gripper that closes straight down on cloth lying flat on the table holds nothing, because both fingers end up on top of it. To pick cloth up, bring the open gripper down onto the bare table just beside an edge of the cloth, then move it under that edge, low and leaning inward, so one finger is underneath before you close.

Build smooth motions from these planners, which compute rows without moving anything:

| Call | Result |
|---|---|
| `r.fk(joints, arm)` | Modelled gripper `position`, 3x3 `orientation`, `tilt` and `roll` for any 12-angle pose |
| `r.ik_to(joints, arm, [x, y, z], tilt=None, roll=None)` | One 12-angle target placing that gripper at a position, optionally at a set tilt and roll |
| `r.ik(obs, arm, [dx, dy, dz])` | One 12-angle target displacing that gripper, e.g. `[0, 0, 0.01]` for 1 cm up |
| `r.joint_path(start, end, steps)` | Rows easing all joints from one pose to another |
| `r.cartesian_path(joints, {"left": [x, y, z]}, steps, tilt=None, roll=None)` | Rows carrying one or both grippers in straight lines, holding tilt and roll if given |

```python
goal = [obs["grippers"]["left"][0] + 0.05, obs["grippers"]["left"][1], 0.06]
rows = r.cartesian_path(obs["joints"], {"left": goal}, 40)
obs = r.submit(obs["frame"], rows + [rows[-1]] * 5)   # hold briefly to settle
```

Each arm has five joints, so beside position a goal can fix two more things. `tilt` is the angle in radians of the gripper's forward axis from straight down: 0 points the fingertips straight down, π/2 is level and pointing away from the arm's base, and negative values lean back toward the base. `roll` is the wrist roll joint angle, which turns the jaws about that forward axis. Left out, each falls out of the solution and changes along a path. Not every position can be reached at every tilt; the planner raises when it cannot. Holding tilt makes planning slower, about 25 ms per row for each arm.

```python
base = r.to_base("left", above)
down = r.ik_to(obs["joints"], "left", base, tilt=0, roll=0)        # fingertips straight down
rows = r.joint_path(obs["joints"], down, 60)
rows += r.cartesian_path(down, {"left": [base[0], base[1], base[2] - 0.07]}, 40, tilt=0, roll=0)
```

Planning preserves both gripper commands and the other arm. It knows nothing of the table, the cloth, collisions or lag. Use measured joints, the cameras and depth to check what actually happened.

You can write, run and revise your own code throughout the episode. Building your own motion and checking functions on top of these calls is expected.

## Success and limits

A fold is judged automatically from where a few landmarks on the garment end up. It must finish as a flat, compact rectangle. Scrunching or rolling does not count.

| Garment | Fold |
|---|---|
| Top, long or short sleeves | Fold each sleeve inward across the chest so the sleeve ends meet near the middle. Then fold the bottom hem up to the shoulders. Keep the top at full width: the left and right sides must not be gathered together |
| Long trousers | Lay one leg on top of the other. Then fold the ankles up to the waistband, so the trousers end at half length |
| Shorts | Fold in half left to right so one leg lies on the other and the waistband corners meet. Do not shorten them |

When the fold is judged complete the episode ends with a done response whose reason is `success`. A good fold stays in place on its own once you let go of it.

An episode also ends when `remaining` reaches zero, and with reason `simulator_unstable` if the physics breaks down and the joint readings stop being physical. Slow down and avoid pressing the arms into the table when that happens.

A session may give you more than one episode. `obs = r.reset()` abandons the current episode and starts the next with the same garment laid out flat again, the arms at rest and a full `remaining`. Use it when the garment is in a worse state than a fresh start, or after an episode ends. It raises when `episodes_left` is zero. The garment's position and angle on the table can differ from one episode to the next, and will differ in later sessions, so look before you act. Files in `work/` and anything you have learned carry over; the garment's state does not.

The session ends if no targets arrive before `stall_seconds_left` runs out, so submit at least every 6 minutes; a one-step hold is enough. Between episodes the same clock runs until you call `r.reset()`.

## What you are building

Your job in this session is to fold the garment yourself, episode after episode, each time from wherever it has been laid. Look, grasp, fold, check the result and fix what goes wrong. Getting real folds is how you find out what works.

As you go, build up the code you fold with. Each time something works, turn it into a function and call it in the next episode, so that by the later episodes you are folding with your own library and improving it, not starting over. Keep that library in `work/`: a persistent folder of notes, skills and code.

When your episodes are over, `work/` is handed to another agent. It will face a different start, and in later sessions a different garment or a different kind of garment. It picks the folder up, folds with it, and keeps debugging and extending it, as you did. Over many sessions the aim is a system that folds many kinds of clothing.

So the code is first for you to fold with now, and then for a capable colleague who was not here. Both ask for the same things:

- **Build methods, not recordings.** A list of joint targets that folded this garment here will not fold it somewhere else, including in your own next episode. Code that finds the garment in the camera and acts relative to what it finds will.
- **Take what varies as input.** Where the garment lies, how it is turned, its size and outline, and which kind it is.
- **Test on every new start.** Each episode lays the garment somewhere else, so each one shows whether the code from the last still works. When it does not, fix the code, not only this fold.
- **Say what you verified and what you did not.** Note which starts and garments a method has worked on, how often, and how it fails.
- **Leave it tidy.** Before the session ends, remove one-off scripts and dead ends, and keep one place that says what is in the folder and how to use it. Record the dead ends as a sentence each, so they are not tried again.

Choose the names, formats and layout yourself. If `work/` already holds files, they are this system so far: read them, fold with what holds up, and fix or replace what does not.

Use only the public Robot interface for sensing and acting.
