Fold the single garment on the table. It may be a long-sleeved top, a short-sleeved top, long trousers or shorts; work out which from the cameras. You have three cameras and two SO-101 arms. Work from this directory. Use Python from the terminal to import the robot client. This example reads a camera frame without moving anything.

```python
from foldkit import Robot
r = Robot()
print(r.spec())
obs = r.observe()
if not obs.get("done"):
    print(obs["step"], obs["remaining"], obs["joints"], obs["grippers"])
    r.photo(obs, "top", "scratch/top.png")
```

Open the PNG with your image-viewing tool. `top` is a fixed overhead camera with a known pose and a depth image. The other camera names are `left` and `right`. Each points outward from its wrist and moves with it. A camera read returns the image for the paused observation. You can open another Python process and recover the same frame with `observe()`.

## Observing

The simulator is paused whenever you hold an observation. Thinking, planning and looking cost no steps. `observe()` returns:

| Key | Meaning |
|---|---|
| `frame` | Identifier to pass to `submit` (omitted when `done` is true) |
| `step`, `remaining` | Steps taken and steps left in the episode |
| `episode`, `episodes_left` | Which episode this is, counting from 0, and how many more you may start |
| `start_index`, `start_attempt` | Which garment start layout this episode uses (0-based) and which attempt on that start |
| `starts_total`, `starts_folded`, `can_retry_same_start` | Distinct starts in this session, how many you have folded, and whether `r.reset(same_start=True)` is allowed |
| `practice_category`, `practice_garment_index` | Present **only** in multi-garment practice sessions (`"practice_pool"` in `r.spec()`); **never** present during evaluation |
| `garment_id`, `placement_id` | Train history identifiers for the researcher's observations and comparisons. They are absent from the policy's trial observations and from evaluation. |
| `joints` | 12 measured angles in radians, left arm then right. Within each arm: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper |
| `grippers` | Modelled XYZ, in that arm's own base frame, of the point between each gripper's jaws near the fingertips |
| `grippers_world` | The same positions in the shared world frame |
| `images` | The three camera frames, read with `r.photo` (PNG) or `r.rgb` (uint8 numpy array) |
| `depth` | The overhead depth image, read with `r.depth` |
| `stall_seconds_left` | Time before the simulator gives up waiting for your next submission |
| `session_seconds_left` | Time before your session is stopped |

`r.spec()` returns the fixed facts: the action budget per episode, the number of episodes, `starts`, `varied_starts`, `max_attempts_per_start`, the longest chunk, joint order and limits including the gripper's, units, frames, and under `scene` where the arm bases and the overhead camera are.

## Seeing in 3D

There is one world frame in metres with z up. The overhead camera is calibrated in it, so a pixel in the `top` image can be turned into a place to reach for.

| Call | Result |
|---|---|
| `r.rgb(obs, camera)` | `(H, W, 3)` uint8 numpy array for `top`, `left`, or `right` |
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

`next_obs = r.submit(obs["frame"], rows)` sends a list of successive absolute joint targets, one row of 12 radians per step, up to `spec()["max_chunk"]` rows. The simulator runs them all and pauses again. A `done` response contains the termination `reason`; for `success` and `budget`, it also includes the final camera images, depth, and joint state (without a `frame` to submit) so you can inspect the end result with `r.photo`, `r.rgb`, or `r.depth`. Sending `[obs["joints"]]` holds the measured pose for one step.

The joints follow a target with a lag of a few steps, so a row is a command, not a guarantee. Fast motion drags and flings cloth. One step is 1/90 s of simulated time and takes roughly a third of a second to run, so a 300-row chunk takes about two minutes. Keep single shell commands well under five minutes.

The gripper is the sixth angle of each arm. Larger angles open the jaw; confirm with a small test. There is no contact or torque sensor, and thin cloth rarely changes the jaw gap compared to closing on air. Verify a grasp by lifting a few centimetres and checking the cameras and overhead depth (held cloth visibly rises above `r.table_height(obs)` around the fingertips).

Each SO-101 gripper has one fixed jaw and one moving jaw. `grippers` / `grippers_world` is the modelled point between the jaws near the fingertips—not the lowest physical point of the wrist or open jaw when tilted. At `roll=0`, the moving jaw swings in the arm's vertical plane; rolling near `±π/2` turns the jaws to close sideways across the table. Pushing an open jaw hard below `r.table_height(obs)` can destabilize the physics (`simulator_unstable`), so approach table height cautiously.

A gripper that closes straight down on cloth lying flat on the table holds nothing, because both fingers end up on top of it. To pick cloth up, bring the open gripper down onto the bare table just beside an edge of the cloth, then move it under that edge, low and leaning inward, so one finger is underneath before you close.

Build smooth motions from these planners, which compute rows without moving anything:

| Call | Result |
|---|---|
| `r.fk(joints, arm)` | Modelled gripper `position`, 3x3 `orientation`, `tilt` and `roll` for any 12-angle pose |
| `r.ik_to(joints, arm, [x, y, z], tilt=None, roll=None)` | One 12-angle target placing that gripper at a position, optionally at a set tilt and roll |
| `r.ik(obs, arm, [dx, dy, dz])` | One 12-angle target displacing that gripper, e.g. `[0, 0, 0.01]` for 1 cm up |
| `r.joint_path(start, end, steps)` | Rows easing all joints from one pose to another |
| `r.cartesian_path(joints, {"left": [x, y, z]}, steps, tilt=None, roll=None, gripper=None)` | Rows carrying one or both grippers in straight lines; `tilt`, `roll` and `gripper` may be a constant, a `(start, end)` pair interpolated smoothly (`None` = starting value), or a dict by arm |

```python
goal = [obs["grippers"]["left"][0] + 0.05, obs["grippers"]["left"][1], 0.06]
rows = r.cartesian_path(obs["joints"], {"left": goal}, 40)
obs = r.submit(obs["frame"], rows + [rows[-1]] * 5)   # hold briefly to settle
```

Each arm has five joints, so beside position a goal can fix two more things. `tilt` is the angle in radians of the gripper's forward axis from straight down: 0 points the fingertips straight down, π/2 is level and pointing away from the arm's base, and negative values lean back toward the base. `roll` is the wrist roll joint angle, which turns the jaws about that forward axis. Left out, each falls out of the solution and changes along a path. Not every position can be reached at every tilt; the planner raises with the closest error achieved when it cannot.

```python
base = r.to_base("left", above)
down = r.ik_to(obs["joints"], "left", base, tilt=0, roll=0)        # fingertips straight down
rows = r.joint_path(obs["joints"], down, 60)
rows += r.cartesian_path(down, {"left": [base[0], base[1], base[2] - 0.07]}, 40, tilt=0, roll=0)
```

Planning preserves both gripper commands (unless `gripper` is specified) and the other arm. It knows nothing of the table, the cloth, collisions or lag. Use measured joints, the cameras and depth to check what actually happened.

You can write, run and revise your own code throughout the episode. Building your own motion and checking functions on top of these calls is expected.

## Success and limits

A fold is judged automatically from where a few landmarks on the garment end up. Nothing else is judged. The exact conditions are listed under "What the scorer tests" below; scrunching or rolling the garment does not satisfy them.

**Practice-only scorer feedback.** In practice sessions each observation, including the final frame of an episode, carries `obs["fold_checks"] = {"passed": [...], "distances": [...], "scored_step": n}`: one entry per condition the scorer tests for the garment on the table. The fold counts only when every condition passes at once. A distance is the scorer's own measurement for that condition divided by its threshold, so 1.0 is the pass line; the conditions and their directions are listed under "What the scorer tests" below, in the same order. The scorer runs only on every 30th step (steps 29, 59, 89, ...): between those steps the values are the last ones it computed, and `success` can only be declared on one of them. `scored_step` is the step the values were computed on (0 is the reading taken at reset), so compare it with `obs["step"]` to see how stale a reading is. On the final `success` frame it is the scoring step itself, one past that frame's `step`. `r.history()` keeps each finished episode's final `checks_passed`. Evaluation gives none of this: the key is absent there, so `work/fold.py` must never read it. The harness checks this when the session ends and reports any Python file in `work/`, outside `work/tests/` and files named `test_*.py` or `*_test.py`, that mentions `fold_checks`. Keep code that reads the checks in `scratch/` or in tests. Use it only to understand why a fold did not count and to fix the library.

**What the scorer tests.** These are the competition's own conditions, in evaluation as in practice. Every garment has six landmark points fixed to its cloth, `p0` to `p5`. The scorer measures straight-line 3D distances between pairs of them and compares each with a threshold; the fold counts when every condition for the category passes on the same scoring step. Each threshold is a per-garment length multiplied by the garment's scale, so it differs from garment to garment; `fold_checks["distances"]` gives each distance divided by its threshold.

| Category | Condition 1 | Condition 2 | Condition 3 | Condition 4 | Condition 5 |
|---|---|---|---|---|---|
| `top_long`, `top_short` | `p0`–`p4` at most | `p2`–`p3` at most | `p1`–`p5` at most | `p0`–`p1` at least | `p4`–`p5` at least |
| `pant_short` | `p0`–`p1` at most | `p4`–`p5` at most | `p0`–`p4` at least | `p1`–`p5` at least | |
| `pant_long` | `p0`–`p4` at most | `p0`–`p2` at least | `p1`–`p3` at least | `p1`–`p5` at most | |

"At most" conditions bring two landmarks together: they pass when the ratio is 1.0 or less. "At least" conditions keep two landmarks apart, which means the cloth between them must stay flat and unbunched: they pass when the ratio is 1.0 or more. Nothing else is tested: not neatness, not where on the table the garment ends up, not whether the arms have let go.

The landmarks sit in the same places on every garment of a category. `p0`, `p2`, `p4` are on one side of the garment and `p1`, `p3`, `p5` are the matching points on the other side.

| Category | `p0`, `p1` | `p2`, `p3` | `p4`, `p5` |
|---|---|---|---|
| `top_long`, `top_short` | the two shoulders, either side of the collar | the two sleeve ends | the two corners of the bottom hem |
| `pant_short` | the two ends of the waistband | the two outer edges at hip height (not tested) | the two leg hems |
| `pant_long` | the two ends of the waistband | the two knees | the two ankle cuffs |

So in plain terms:

- **Tops:** each bottom hem corner is brought up to the shoulder on its own side, the two sleeve ends are brought together, and the shoulders stay apart from each other, as do the hem corners.
- **Shorts:** the two ends of the waistband are brought together and so are the two leg hems, while on each side the waistband stays its full distance from the leg hem.
- **Long trousers:** on each leg the ankle cuff is brought up to the waistband end on its own side, while the knee stays its full distance from that waistband end. No condition compares one leg with the other.

Which side is which on the table, and how each threshold compares with the garment's size, you can read from the reset reading (`scored_step` 0, garment lying flat) and by moving one part of the cloth and watching which ratios change. Write what you establish in `work/STATE.md`.

When the fold is judged complete the episode ends with a done response whose reason is `success`. That happens on the first scoring step where every condition passes at once, whether or not the arms still hold the cloth, and nothing after that step is judged. So a fold needs only to be in place on one scoring step: time the finish to reach it with steps to spare, and hold the finished pose across the next scoring step instead of releasing and retreating first if the release tends to disturb the cloth.

The reverse also holds, in evaluation as much as in practice: if you are still receiving observations after your finished fold has crossed a scoring step, the fold did not count. An episode that has not ended is one that has not succeeded. The unused steps are then free, so `work/fold.py` must not exit there. It should look at the cameras and depth again, work out what is off (a layer not far enough over, edges not aligned, cloth dragged out of place), correct it, cross another scoring step, and repeat until the episode ends or `remaining` runs out. Use the practice-only checks to learn which condition each of your folds tends to miss and what that looks like from the cameras, so the correction can be chosen from the cameras alone.

An episode ends when `remaining` reaches zero. In the Train pool, the harness checks the settled garment and joint readings before showing the first frame. If that start is invalid, it restarts the simulator and retries the same request without spending another episode or attempt. Wait for `observe()` or `reset()` to return. Recovery takes wall time.

If joint readings become invalid after a command, the attempt counts and ends with `simulator_unstable`. The harness discards queued commands and restarts the simulator before the next episode. Choose the next start with `reset()` as usual. Reusing a start preserves its settings. The settled cloth can still shift slightly.

A session may give you multiple episodes and multiple garment starts:

- `obs = r.reset()` abandons the current episode (or starts the next after a `done` response) and advances to the **next garment start** with the garment laid out flat, the arms at rest, and a full `remaining`.
- `obs = r.reset(same_start=True)` retries the current failed or unfinished garment start. Check `obs["can_retry_same_start"]` for availability. In a Train practice pool, `r.reset(practice_start=i)` can also revisit a previously successful start for comparison. Both use the same per-start attempt limit.
- In multi-garment practice sessions (`"practice_pool"` in `r.spec()`), `obs = r.reset(category="pant_long")` (choosing from `"pant_short"`, `"pant_long"`, `"top_short"`, `"top_long"`, optionally with `garment_index=0..N-1`) switches garments in place (~5 s) with a fresh random pose. During those practice sessions `obs["practice_category"]` names the current category, **but evaluation sessions never provide `practice_category`**—your folding entrypoint (`python -m work.fold`) must detect the garment category from camera/depth observations alone.
- `r.trial(category=None, garment_index=None, same_start=False, montage=None)` runs one whole attempt of `python -m work.fold` the way the verifier does: it starts a new episode (unless the current one is untouched), runs the module as a separate process, and returns `reason`, `steps`, `returncode`, the ends of `stdout` and `stderr`, the practice labels, `episodes_left`, `session_seconds_left` (when available), and the final `fold_checks`. With `montage="scratch/trial.png"` it also writes one image of the overhead view every 60 steps plus the final frame. Use it instead of writing your own trial loop. A full-length attempt takes about four minutes, so give the shell command that calls it a timeout of at least five; if a command is cut off mid-trial the module may keep running, so call `r.observe()` and wait for the episode to end before starting anything else.
- For detailed review on Train, use `result = r.trial(review=True)`. Its `result["review"]` lists the actual scoring steps, ratios and last available camera step. Before resetting, use `frame = r.review(result["episode"], step=120)` for any recorded step. Use `r.photo(frame, "right", "scratch/wrist.png")`, `r.rgb(frame, "top")`, and `r.depth(frame)` on that same observation. Wrist images retain their native refresh rate. For a sheet of a chosen interval and camera, use `frames = [r.review(result["episode"], s)["images"]["top"] for s in range(120, 181, 5)]` and `r.montage(frames, "scratch/interval.png")` when those steps exist. For an interactive attempt or demo replay, call `r.record_review()` on the paused starting frame, then `r.review(episode)` for its timeline. A terminal score may arrive after the last camera frame. Resetting clears the recording, so save any selected fixtures first.
- **Demonstrations.** When `r.spec()` has `"demos"`, the organizers' demonstrations for the practice garments are available, 25 for each garment, each from a different start. They are the dataset the competition gives every entrant. They were produced by the organizers' own scripted folding routine, so they are consistent from one garment to the next and show one clean fold each, with no mistakes and no corrections. `spec()["demos"][category][garment_index]` lists the step count of each. `obs = r.reset(category="pant_long", garment_index=0, demo=2)` lays that garment where demonstration 2 was recorded, and `rows = r.demo("pant_long", 0, 2)` returns its joint targets, ready for `r.submit` in chunks of `max_chunk`. Replay one, hold the last row for 60 more steps, and watch the cameras and `fold_checks` to learn where a working fold grasps, how far it carries the cloth, and which motion satisfies which condition. `r.demo` only reads the recording, so it does not use an episode: comparing the joint targets across several starts of one garment, and across garments, shows how the routine adapts to where the cloth lies. A demonstration is one way to fold, not the required way; your fold needs only to meet the scorer's conditions. A recording folds only the start it was recorded from, so it is something to study, not something `work/fold.py` can replay; evaluation has no demonstrations.
- `r.history()` lists every finished episode of this session as the simulator recorded it: `episode`, `steps`, `reason` (`success`, `reset`, `budget`, ...), `code` (a short digest of the `work/` control files that last ran in it) and, in multi-garment practice sessions, `category`, `garment_index`, `demo` (for a start laid out from a demonstration) and `checks_passed`. Count results from this, not from memory.
- All reset calls raise when `episodes_left` is zero. Files in `work/` carry over across episodes and sessions; the garment's state does not.
- Each episode uses one slot, including a retry or a reset after observations alone. Reading demonstrations or archived Train data uses no additional slots.

Call `r.budget()` at any time during practice, including while a trial runs. It returns `session_seconds_left`, `episodes_left` (new episodes available after the current one), `model_calls_left` and `estimated_usd_left` (the session’s model budget). Each practice trial prints this status to stderr and includes it in `result["budget"]`. An unavailable live counter is `None` and prints as “unknown.” Rho-agent reports live model calls and estimated spend.

The session ends if no targets arrive before `stall_seconds_left` runs out, so submit at least every 6 minutes; a one-step hold is enough. Between episodes the same clock runs until you call `r.reset()`.

### Compare two policy revisions on Train

Commit both versions in `work/`. Run the example from the **practice workspace root**, the directory containing both `foldkit/` and `work/`. Replace `baseline` and `candidate` with the two Git commit IDs or tags you choose. Both versions run on each paired placement, then the candidate runs alone on fresh positions of that garment. This example uses five trial episodes.

```python
from foldkit import Robot

r = Robot()
for row in r.compare("baseline", "candidate", category="top_short", garment_index=0,
                     pairs=2, fresh=1):
    print(row["role"], row.get("start_index"), row.get("revision", "")[:8],
          row["reason"], row["steps"], row.get("fold_checks"), row.get("log_dir"), flush=True)
```

To choose several garments in one call, pass `garments=[("top_short", 0), ("top_short", 3), ("pant_long", 1)]` in place of `category` and `garment_index`. The `pairs` and `fresh` counts apply to each garment. Before spending an episode, the runner checks both entrypoints and the budget for the whole comparison. If the Python control files are identical it tells you and runs the requested repeats. The first baseline can use the current untouched placement of the requested garment. If another terminal changes that frame, restart the comparison. Both revisions get the same placement seed within a pair. Cloth motion can still vary.

Each result includes the episode and start index, remaining budget, and the final scorer readings when available. If a policy crashes or times out before its first action, the runner returns the diagnostic row with `comparison_stopped` and ends the batch. Ordinary fold failures still count in the comparison.

Each revision trial saves its diagnostics in a separate `log_dir` under the practice workspace's `scratch/`. Look there for `stdout.log`, `stderr.log` and the policy's own small `.log` and `.txt` files. With `review=True`, inspect or save camera frames inside the loop before advancing to the next episode. Allow 2–3.5 minutes per episode when setting a shell timeout, or run one trial per shell command.

For one trial at a time, use `r.trial(revision="baseline", category="top_short", garment_index=0)`, save its `start_index`, then pass that index to `r.trial(revision="candidate", practice_start=i)`. Start indices belong to this practice session. Each execution uses the normal episode budget and runs the committed files in a temporary workspace with its own scratch directory. Your working copy and staged edits stay available between trials. While a Train trial runs, other terminals can observe it. The policy submits through the URL in `LAUNDRY_URL` (used by `Robot()`). If it returns early, you can use the remaining steps interactively.

### See what a revision has run on

`report = r.coverage("HEAD")` reads this session’s history and the episode tables carried forward in `work/logs/`. It spends no episodes. Each category in `report["baseline"]["pinned"]` shows the garment count and pool indices, distinct placement count, total attempts and repeat attempts for that exact commit. Seven trials on one demonstration placement count as one placement and six repeats. `outcomes` counts completed trials. `incomplete` counts attempts that executed actions and ended early, by the recorded episode ending.

`same_python` includes runs of `work.fold` with the same verified Python control files, including working-copy runs or runs of another commit. Other files a policy reads can differ. Older episode tables recorded only the code at the last action. Their `legacy_last_submit` counts use session-local garment indices and placements. Earlier sessions may have used different garment lists. Interactive, mixed and zero-step episodes stay in `r.history()` and contribute no policy coverage.

`r.coverage("baseline", "candidate")` adds a candidate summary and `control_code_changed`. Under `report["placements"]["pinned"]`, `matched`, `baseline_only` and `candidate_only` list placements and outcomes on each side. The same breakdown is available by Python content and for older records when the two control digests differ. A Train `placement_id` identifies a layout across repeats. Use the current session’s `start_index` to replay it.

## What you are building

Your job in this session is to build and harden a reusable, camera-driven folding library in `work/` across as many distinct starts and garment categories as this session offers. Do not stop after your first fold if episodes remain—test on new poses and categories, fix what goes wrong, and verify generalizations.

### Persistent Train data and offline analysis

The practice researcher can use `r.dataset()` from a terminal or scratch script. This includes finished episodes from this session and the Train archives supplied by the launcher. A reset keeps these samples. Call it again to see newly finished episodes. Keep research and scorer labels out of the autonomous entrypoint. Evaluation has no dataset access.

```python
from foldkit import Robot
from foldkit.experience import fit_classifier, evaluate
r = Robot()
data = r.dataset(category="top_short", run_kind="policy")
print(data.coverage("width_m", width=0.05))
if data:
    ep = data[0]
    print(ep.meta, ep.scores())
    print(ep.motion()["samples"][:2])
    if 0 in ep.meta["frames"]:
        rgb = r.rgb(ep.frame(0), "top")
```

- Use `data.select(reason="budget")` or filter by exact metadata fields. `ep.meta` includes session, episode, garment and placement IDs, outcome, run kind, control digest, scene calibration, available frame steps and diagnostics. `ep.revision` is a pinned commit when verified. Working copies can have a digest without a revision. The full archive includes interactive attempts, resets and interruptions. Filter for your question.
- `ep.frame(step)` returns a sampled observation without scorer labels. The archive keeps step zero, every tenth step and the last valid observation when available. RGB from all three cameras uses JPEG. Depth is lossless. For exact images or other steps in the active episode, still use `review=True` before reset. `ep.motion()` includes all issued commands and valid joint samples, with modelled gripper positions. A sample's target is the preceding command, absent at step zero. A final command may have no following observation. `ep.scores()` is a separate timeline keyed by `scored_step`. A terminal score can arrive after the last image. Check `ep.meta["diagnostics"]["recording_errors"]` for missing data.
- `train, valid = data.split(by="garment", fraction=.2, seed=0)` holds out entire garments. Use `by="placement"` to hold out starts including every repeat. Both require at least two groups. Split before fitting or tuning. `fit_classifier(train, features, step=100, label=label)` fits a NumPy linear classifier with ridge regularization. Supply a function from a frame to a finite feature vector and a function from an episode to a scalar class. `evaluate(predictor, valid, step=100, label=label)` reports accuracy and evaluated/skipped counts. Both default to final success as the label. Missing steps are skipped, so later steps can exclude early successes. You can also use your own models.
- `data.coverage(feature, width)` groups by category and lower bin edge. Missing values have edge `None`. Features include approximate initial footprint `x_m`, `y_m`, `width_m`, `length_m`, `area_m2`, `aspect` and principal axis `axis_deg` modulo 180. These come from depth and may include segmentation errors. Execution features include maximum horizontal gripper reach `reach_m`, minimum joint limit margin `limit_margin_rad`, `tracking_mae_rad` and `steps`.
- `ep = data.sample("x_m", width=.05, seed=1)` chooses a placement from a sparsely represented observed bin, counting distinct placements. It cannot synthesize unseen poses. Use normal fresh starts to expand support. Save `ep.meta["id"]` to assemble a persistent suite. Replay with `r.trial(revision="HEAD", practice_start=ep.meta["id"])` or iterate `r.regression("HEAD~1", "HEAD", [ep])` for paired results. Each pair consumes two new episodes. Replays obey the per-session attempt cap and require the original garment in the current pool and the same demonstration if applicable. A numeric start index is still local to the current session.

On Dev, `DEV_OUTPUT.md` also includes scorer trajectories, simultaneous pass counts, measured motion and tracking summaries, and links to failed-trial contact sheets when recorded. Stationary means every measured joint changed by less than 0.001 rad from the previous sample. Repeated commands count identical consecutive issued targets. Instability diagnostics include recent valid measurements, the last command and invalid joint indices. These summaries describe observations and do not establish the cause of a failure.

For optional first-pass statistics, print the exact line `FOLD_PASS first` at the beginning of the initial pass and `FOLD_PASS recovery` when a later correction begins. Dev reports these self-reported stages separately from official scoring. Unmarked trials are excluded from these statistics.

### Train variation and recognition checks

`r.spec().get("train_variation", "off")` gives the default for fresh practice starts. In `pose` mode, the simulator varies overall size, placement and appearance. In `shape` mode, it can also change body and sleeve proportions, waist and leg dimensions, and taper. Scoring distances follow each changed landmark pair. A variant keeps its source garment ID and has its own placement ID.

In either enabled mode, `r.reset(variation="off")` gets a fresh original garment. You can combine it with `category` and `garment_index`. Run `r.trial()` on the untouched frame to try your code there. A shape session also accepts `variation="pose"`. Demo resets always use the original. Retries and replays reuse their existing variation. Each physical start or retry costs an episode. After a varied attempt, `ep.meta["variation"]` in `r.dataset()` records the changes for offline analysis.

Some garment IDs share the same original mesh. To measure transfer across shapes, split the recorded data by `geometry` before making synthetic examples. This keeps all appearances, placements and descendants of a source mesh together. Each category with at least two recorded geometries contributes at least one to each side. A category with only one stays in training. You need at least one category with two shapes for this split.

```python
from foldkit import Robot
from foldkit.variants import Transform, sample_transforms, variants

data = Robot().dataset()
train, held = data.split(by="geometry", fraction=.2, seed=7)
changes = [Transform(), *sample_transforms(32, seed=7)]
for example in variants(held, changes):
    xyz = example.xyz  # Nx3 world coordinates in metres
    # Run your own predictor on xyz. Compare its output to example.category.
```

`variants` reads frame zero once per distinct placement with a recording. Its default crop selects points 3–40 mm above the estimated table and away from the arm bases. Pass `foreground=your_function` to select points from the full valid XYZ cloud yourself. Use `Transform(scale_x=1.05, scale_y=.95).apply(xyz)` for a specific change. These checks cost no episodes. They test recognition on transformed observations. Report them separately from physical folds. The offline tools and labels belong in research scripts and tests, outside the autonomous entrypoint.

## Evaluation

**Automated evaluation contract (`python -m work.fold`):** After a practice session, an automated zero-shot verifier runs **`python -m work.fold`** (with no CLI arguments, connecting via `Robot()`) on unseen starts and unseen garments across **all four categories** (`pant_short`, `pant_long`, `top_short`, `top_long`) with **one episode per trial (no resets, no `practice_category` key) and a 600-step action budget**.
- `work/__init__.py` and `work/fold.py` MUST exist and be runnable directly via `python -m work.fold`.
- Each evaluation trial starts with empty history and reports a single episode at index zero. The policy and its assets are read-only. Use `scratch/` for temporary files. Scratch, home and temporary storage are fresh for each trial. Git history, `work/logs/` and practice recordings are unavailable.
- `work.fold` must automatically classify the garment from camera/depth observations, complete a clean fold well under 600 steps (ideally 200–450 steps), and **never** call `r.reset()` or read `obs["practice_category"]`.
- `work.fold` must keep working until the episode ends: when a finished fold crosses a scoring step without `success`, it re-observes and corrects the fold with the steps that remain. Returning while `remaining` is still large and the episode is still open throws those steps away.
- If `DEV_REPORT.md` is present, it gives the validation score of each prior commit and, for matched starts in the last two evaluations, per-category counts of folds gained and lost. For each failed trial, compare the end step with the step of the last scorer reading. The report counts misses on trials that reached the step budget separately from readings on interrupted trials. `DEV_OUTPUT.md` contains your program’s output under the same trial numbers.

Keep the workspace split cleanly by purpose:

- **`scratch/` (ephemeral, NOT carried over):** put debug PNGs, raw `.npy` action dumps, and throwaway probe scripts here.
- **`work/` (persistent Git repo, carried to the next agent):** keep only reusable library code (including `work/__init__.py` and `work/fold.py`), offline tests, lightweight observation fixtures, `work/README.md`, and `work/STATE.md` (your cross-session lab notebook of verified behavior, failure modes, failed lessons / dead ends, and next hypotheses — no length limit). Commit clean milestones with `git -C work add -A && git -C work commit -m ...`.
- **No untested post-episode control edits:** once `episodes_left == 0`, do NOT make blind edits to control code (`work/*.py`). If your final episode broke something, `git checkout` or `git revert` to an earlier commit that actually ran on the simulator. When the session ends, the harness writes that episode record to `work/logs/session-<time>/episodes.tsv`, copies `.log`/`.txt` files from `scratch/` beside it, runs `python -m work.test_offline` (or, without that file, the tests under `work/tests/`) and `import work.fold` with the robot unreachable, and commits everything in `work/`; earlier sessions' records are already there. It then verifies that final control files match a simulator-tested snapshot from this session and automatically reverts untested control edits (preserving docs, `work/STATE.md`, fixtures, and offline tests).

After a successful handover, the verifier evaluates a frozen copy of your tested policy. A later practice session can inherit the full `work/` repository, including Git history, along with the scores.

So the code is first for you to fold with now, and then for both the automated verifier and a capable colleague who was not here. All three ask for the same things:

- **Build methods, not recordings.** A list of joint targets that folded this garment here will not fold it somewhere else, including in your own next start. Code that finds the garment in the camera/depth and acts relative to what it finds will.
- **Optimize for first-try, autonomous folds under 600 steps, and leave room for a second try.** A first pass that finishes by about step 300 leaves a full correction pass if it does not count. Avoid slow redundant stages, overly conservative step counts, or workflows that depend on eyeballing pixels by hand when automatic camera/depth detection can do the job cleanly.
- **Take what varies as input.** Where the garment lies, how it is turned, its size, color/pattern and outline, and which kind it is. Prefer depth/table-plane geometry over fragile color thresholds when locating cloth.
- **Test offline and on every new start.** Save compact observation snapshots (e.g., RGB + depth + scene) from every category you practice in `work/fixtures/` so you and later agents can regression-test garment classification, perception, and IK planning offline across all four categories in milliseconds before spending simulator steps. When a method fails on a new start, fix the method, not only this fold.
- **Say what you verified and what you did not.** Note in `work/README.md` and `work/STATE.md` which starts and categories a method has worked on, how often, step counts, whether it ran autonomously via `python -m work.fold`, and how it fails.
- **Leave it tidy.** Keep throwaway files in `scratch/`, remove superseded scripts from `work/`, and commit your final library state in `work/`. Record dead ends and failed lessons in `work/STATE.md` so later rounds do not repeat them.

Aside from the required `python -m work.fold` entrypoint, choose the internal module names, formats and layout inside `work/` yourself. If `work/` already holds files, they are this system so far: inspect `work/STATE.md` (if present), `work/README.md`, `DEV_REPORT.md` (if present), and `git -C work log`, identify where the library falls short of the 600-step first-try autonomous bar across all four categories, and improve, speed up, or replace what does not hold up.

Use only the public Robot interface for sensing and acting.
