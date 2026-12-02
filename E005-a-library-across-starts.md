# E005: a library that works across starts

[E004](E004-grasp-hint.md) got one fold and [E004b](E004b-saved-files-new-start.md) showed what it saved was a recording: it did not work 5 cm away. E005 changes what the agent is asked to build. The goal is a system that folds many kinds of clothing, held in a persistent folder of notes, skills and code that passes from session to session and from garment to garment.

E005 is the first stage: one pair of shorts, with the garment somewhere else in every episode.

Can the same model, told the start will move and that it is building a library for a later agent, fold the shorts from several starts and leave methods that work from the camera?

Wait for Nathan's go-ahead before launching cloud jobs.

| | |
|---|---|
| Status | Two launches on 2026-12-01 failed on the simulator before the agent could act. A likely cause is fixed but not yet confirmed. Nothing tested yet. See [First launch](#first-launch) |
| Controller | rho-agent (pinned `d8c4176`) with `gpt-6.2-sol`, medium reasoning, as in E004 |
| Run | One practice session on `Pant_Short_Seen_0`, eight episodes of 1,500 actions, each from a different start |
| Starts with | An empty `work/` |
| Limits | $8 of model spend, 150 minutes, 500 model calls |

## What changes from E004

| | E004 | E005 |
|---|---|---|
| Start | The same in every episode | Different in every episode |
| Episodes | 4 | 8 |
| What the brief asks for | Fold the garment; save what you want | Fold the garment, and build a library a later agent will use on other starts and garments |
| Time limit | 90 minutes | 150 minutes |

The model, its reasoning setting and the spend cap are the same as in E004, so a difference in outcome comes from the starts, the episodes or the brief. The grasp hint stays in the brief. The robot client, the action budget per episode and the scorer are unchanged.

## What the brief now says

The closing section of [TASK.md](TASK.md) is new. In summary:

- `work/` is the system being built, and it is handed on.
- Another agent will be in the loop later, with this folder, to fold other starts and garments and to debug and refine the library. The code does not have to run unattended.
- Save methods that find the garment in the camera, not recordings of joint targets.
- Take what varies as input: position, angle, size, kind of garment.
- Record what was verified, on which starts, and how it fails.
- Tidy the folder before the session ends.
- Use spare episodes to test a method on a new start.

The reset paragraph now says the garment's position and angle can differ between episodes and will differ in later sessions.

Nothing about the scorer's landmarks or thresholds is added.

## The starts

The starts are the recorded start poses of the organizers' demonstrations for this garment, so each is known to be foldable: [E003a](E003a-replaying-demonstrations.md) replayed 24 of 25.

| Set | Demonstrations | File |
|---|---|---|
| Practice, one per episode in this order | 1, 2, 4, 5, 6, 7, 8, 9 | `starts/pant_short_seen_0-practice.json` |
| Held out for later evaluation | 3, 11 to 19 | `starts/pant_short_seen_0-held-out.json` |

They spread over about 10 cm in x and 7 cm in y, with the garment turned differently in each. Only the poses are used. The agent never sees the demonstrations' motions. Demonstration 3 is E004b's start, and demonstration 10 is left out because its replay failed.

## What this can and cannot show

- **It can show** whether the agent folds from more than one start in a session, which nothing so far has.
- **It can show** what kind of library it leaves: code that locates the garment and acts relative to it, or recordings again.
- **It cannot show** that the library transfers. That is the next stage: a fresh agent with this folder on the held-out starts, then on other garments.
- **Two things change together** against E004: the varied starts and the brief, with more episodes to fit them. They belong together, since the brief describes the varied starts. The model is held fixed.
- **One session is one sample.**

| Outcome | Meaning | Next |
|---|---|---|
| Folds from two or more starts, and the library works from the camera | The process produces something worth carrying forward | Evaluate the frozen library on held-out starts, then a second pair of shorts |
| Folds once, or leaves recordings | The brief or the practice is still not forcing general methods | Read the session before spending on a hand-off |
| No fold | Varied starts are too hard for this model in one session from nothing | Try `gpt-6.2-astra` on the same design, or give a locator |

## Where this goes

Each later stage is its own experiment, decided after the one before. Each starts with the previous stage's `work/`.

| Stage | Garment | Tests |
|---|---|---|
| 1, this experiment | Shorts, first instance | Varied starts |
| 2 | Shorts, another instance | A different size and cut |
| 3 | Long trousers | The same fold on longer cloth, plus a second fold |
| 4 | Short-sleeved top | A new fold |
| 5 | Long-sleeved top | The garment E002 failed on |

Between stages, a short evaluation gives the library to a fresh agent for one episode each on starts it has not practised, and counts folds.

### Keeping evaluation strictly airtight

Ilia Larchenko's official LeHome Sim score (79.63%) evaluated 80 garments × 10 trials: 40 `*_Seen_*` garments (10 per category, which entrants trained BC/RL on) and 40 `*_Unseen_*` garments (8 public, 2 per category, plus 32 private). To keep our practice-to-eval split free of leakage as the library grows across stages:

- **Never practice on any public `*_Unseen_*` garment.** Reserve all 8 public unseen garments (2 per category) strictly for final held-out evaluation.
- **Partition `*_Seen_*` garments too.** Restrict all practice sessions to a fixed subset (e.g. `Seen_0..4`) and hold out the rest (`Seen_5..9`) alongside the public `Unseen_*` garments so held-out tests measure generalization to unseen meshes, cuts, and textures—not only new poses of the same garment.
- **Keep start poses and seeds disjoint.** Practice only on designated practice poses/seeds (e.g. `starts/pant_short_seen_0-practice.json`), never on held-out poses or final evaluation seeds. (Note: demonstration 3 in `pant_short_seen_0-held-out.json` was run once in E004b, though E005 starts from an empty `work/`; demos 11–19 and fresh random seeds are completely untouched.)
- **Freeze `work/` during evaluation.** Give every held-out trial a fresh agent session, an identical frozen copy of `work/` (never carrying edits across eval trials), 1 episode per start, and `--no-consolidate`. Compare against both an empty-`work/` control and Ilia's released `lehome_sim` checkpoint on the exact same garments, initial poses/seeds, and 600-step headline budget.
- **No iterative tuning on the final eval set.** Use intermediate dev checks on held-out starts of practice garments to decide stage transitions; run the final `Unseen_*` + reserved `Seen_5..9` suite only once per frozen library version, without inspecting failures to patch the library for those garments.

## First launch

The first launch tested nothing. The simulator process aborted as it ran the first of the agent's first 207 actions, about three minutes into the session. The agent got no more camera frames, could not start another episode, and stopped after ten minutes having spent $0.37. It saved a plan it could not check.

- **No error in the log.** The simulator's log shows only its abort handler, with nothing before it. Earlier agent sessions on this VM image did not do this.
- **Not obviously the new options.** The start pose was placed and logged correctly, and that start folded when its demonstration was replayed in E003a. This does not rule them out.
- **A second fault it exposed.** When the simulator dies, the bridge keeps telling the agent that episodes are left. It should end the session with a clear reason.

Results are in `results/laundry-practice-20261201T0315Z-job-7/practice-20261201T031737Z/`.

A second launch the same day aborted at the same point, so this is not a one-off. One pattern separates the failures from the sessions that worked: how long the simulator waited for its first action.

| Session | Wait from garment reset to first action | Simulator |
|---|---|---|
| E004 | 75 s | Ran |
| E004a | 17 s | Ran |
| E004b | 75 s | Ran |
| E005, first launch | 136 s | Aborted |
| E005, second launch | 144 s | Aborted |

With the longer brief the agent reads and plans for longer before it moves.

The likely cause is Isaac Sim's hang detector. Its app configuration on the VM sets `hangDetector.enabled = true` and `hangDetector.timeout = 120`. The simulator's main loop is blocked while it waits for the agent's next action, and across every session that kept running, the longest such wait was 97 seconds. Both failures waited longer than 120.

`scripts/run-agent-sim.sh` now starts the simulator with the hang detector off. This is not yet confirmed by a run. The lift check at the start of each job uses the same launch, so a rejected setting would show there before any model spend.

## What changed in the code

Full breakdown and rationale are recorded in [notes/2026-12-01-harness-and-library-upgrades.md](notes/2026-12-01-harness-and-library-upgrades.md).

- `scripts/submit-practice.py` takes `--starts`, `--episodes` (can exceed `len(--starts)` to allow per-start retries), `--max-attempts-per-start`, `--model`, `--reasoning-effort`, `--no-consolidate`, and `--max-cost`.
- The bridge supports a pool of distinct starts with decoupled retry (`r.reset(same_start=True)`, capped per start and forbidden after a fold succeeds on that start) vs. advance (`r.reset()`, always advancing to an unfolded start when available).
- Simulator crashes/exits now notify the bridge via `/sim_exited`, immediately terminating the session with `simulator_exited*` instead of hanging with stale `episodes_left`.
- Terminal `done` responses for `success` and `budget` now include the final camera images, depth, and joints so the agent can visually inspect how an episode ended.
- `kinematics.py` now uses an analytical Jacobian for `tilt` (much faster planning), reports closest position/tilt errors on IK failure, and `cartesian_path` supports smooth `(start, end)` interpolation for `tilt`, `roll`, and `gripper`. `client.py` adds `r.rgb(obs, camera)`.
- `scripts/prepare-actor.sh` separates ephemeral `scratch/` from persistent `work/` and initializes `work/` as a Git repository so history carries across sessions.
- `scripts/practice-agent.py` reframes the kickoff prompt around multi-start library building and runs a short post-episode consolidation pass (CPU-only, no robot calls) to tidy `work/`, update `work/README.md`, run offline tests, and commit the final library state.
- `TASK.md` removes the `gripper_load` red herring for thin cloth, documents SO-101 jaw/roll conventions and table-contact stability, documents `scratch/` vs. git-backed `work/` and offline observation fixtures, and explains `same_start` reset semantics.
- `--model gpt-6.2-astra` is available for a later run. Its prices are entered as $8, $0.40 cached and $40 per million tokens, from third-party price lists.
- rho-agent stays at the pinned commit.

## Running it

```bash
~/.local/share/uv/tools/skypilot/bin/python scripts/submit-practice.py --garment Pant_Short_Seen_0 --kind pant_short \
  --starts starts/pant_short_seen_0-practice.json --episodes 14 --max-attempts-per-start 3
```
