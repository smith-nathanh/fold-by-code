# AMP1 ("On Agentic Manipulation Policies", Apple) — summary

Read 2026-11-30. Sources reached: project page, the arXiv HTML full text (v4, all sections and supplement S1–S7), and the code README. Everything was read through a fetch tool that returns extracted text, so figures were not viewed and the quotes below are as relayed by that tool; check wording against the PDF before citing. "Not stated" means I did not find it in the text I read.

## 1. What it is

- **Title:** On Agentic Manipulation Policies (system name: AMP1)
- **Authors:** Bagherieh, Appiah Balaji, Chen, Gonzalez, Heravi, Islam, Li, Regli, Ren, Švec, Yoon (equal contribution), Müller, Koltun — Apple
- **Date:** arXiv 2611.09892v4, 24 Nov 2026
- **Links:** page https://apple-aiml-research.github.io/ml-amp/ · paper https://arxiv.org/abs/2611.09892 · code https://github.com/apple-aiml-research/ml-amp

Summary: a frontier general-purpose model controls a robot by writing Python in a persistent interpreter against a small SDK (sensing, a geometric scene model, validated end-effector motion). There is no robot training and no demonstrations. The paper claims this is more reliable than specialist VLA and WAM policies: 85.6% zero-shot on RoboLab-120 against 49.2% (best VLA) and 42.9% (best WAM), and 104/108 real-robot trials (Abstract). All tasks are rigid-object or articulated-object manipulation with parallel-jaw grippers.

## 2. System design

- **Models (Sec. 2D.1, Fig. 5A):** Gemini 4 Argon, Claude Opus 5.5 / 5 / 4.5, Sonnet 5.5 / 5, Haiku 5.5, plus open-weight models (Qwen3.6/3.8, GLM-5.3 Flash, DeepSeek V4.1 Flash, Kimi K3), each at low and high reasoning. Real robot: Opus 5.5, high reasoning.
- **Harness (Sec. 4A, Fig. 6):** their own, not an off-the-shelf coding agent. Four parts: SDK called from a persistent Python kernel, a robot server, a "route policy" that sets which requests are allowed, and SDK reference docs in the system prompt.
- **Action interface (Sec. 4A.3):** timed end-effector (TCP) waypoints, each with pose, arrival time and a binary gripper command. Not joint commands. The harness interpolates (quintic time scaling), runs damped least-squares IK every control step, and sends joint position targets. A trajectory is validated first (pose error, joint speed, optional sphere-based collision check) and is executed all-or-nothing; a refused one is returned with the reason and the affected steps.
- **Perception (Sec. 4A.1–4A.2):** per-camera RGB, subsampled depth, intrinsics and camera pose; a fused point cloud; a scene model made by voxel clustering (not a learned segmenter) with persistent object IDs and meshes, which the model can correct. Robot state: joints, TCP pose, measured gripper opening in [0,1]. Images enter context only when the model displays them. No privileged object poses are described; in RoboLab depth is noise-free and calibration exact (Sec. 4C). RoboDojo runs are RGB only, no depth or calibration (Sec. 2C).
- **Closed loop (Sec. 4B):** yes, at the turn level. Each turn the model runs code, reads printed output, errors, images, and remaining steps/time, then acts again. Simulation is paused while it reasons (Sec. 4C). It cannot change a trajectory mid-execution (Sec. 3B).
- **Attempts and memory:** zero-shot results are one attempt per episode from a fresh kernel, skills written from scratch each time (Sec. 2A.1, 4B). Mean 34.8 model calls per RoboLab episode for Opus 5.5 (Sec. 2D.3). Turn cap: not stated.
- **Learning from experience (Sec. 2C, Fig. 4):** on RoboDojo a persistent folder (Markdown notes plus a Python library, free format) is read at episode start. Practice budget 48 episodes per task in batches of 4; a separate reflecting agent reads rewards and transcripts and writes the memory; memory is frozen for evaluation. Success 26.4% → 84.1%.

## 3. How it grasps

Paper statements:

- **Default ("basic") harness gives no grasp skill.** Sec. 4A.3: the harness "provides no function that chooses grasps or placements". No grasp planner, no learned grasp model, no pick/place/push primitive.
- **What it does give:** helpers to build a TCP pose from a position and approach direction (for example top-down at a yaw) or to shift a pose along its own axes; a single-pose reachability test; trajectory validation; point clouds and per-object meshes in the robot base frame.
- **The model writes the grasp itself.** Project-page example (banana in bowl, Opus 5.5, eight calls): fit a box to the object's points, grasp at the point nearest their centroid. Across 1,200 RoboLab episodes (Table S2, Fig. 3E): aligns grasp with object axes in 61%, measures the container before placing in 66%, repairs a refused plan in 40%, diagnoses a failed motion in 39%. Also rim/wall grasps, tilted grasps, push, drag, re-grasp.
- **Grasp verification is by sensing, not a force signal.** Gripper command is binary; the only feedback is the measured opening plus cameras and the scene model. In S3 the reading went from 0.28 to 0.55 after a lift, the agent read that as slip and re-perceived. Force or contact sensing: not stated. The system prompt tells the model to update the scene model and look at the cameras after every motion (Sec. 4B).
- **Assistive harness (optional, Sec. 2D.2, Fig. 5B):** adds ranked grasp and placement poses and a motion planner that executes collision-free picks and places with internal retries. Which planner or grasp ranker: not stated. Effect depends on the model: the top four models lose up to 7.5 points with it, the six weakest gain up to 17.6 points, three in the middle are unchanged. The authors' reading (Sec. 2D.2, 3A) is that the routines hide failures from strong models. For weaker models it also cuts turns about 30% and cost 36–39% (S7).
- **Precise motion** is the waypoint + IK + validation path in section 2 above; nothing learned.

My inference: the grasps that work here are geometric grasps of rigid objects from clean metric 3D (centroid, principal axes, top-down approach, binary close). The paper does not show that the same recipe holds for a thin deformable sheet.

## 4. Benchmarks and results

- **RoboLab-120** (Isaac Sim, Franka + Robotiq 2F-85, 3,600 episodes; Sec. 2A.1, Fig. 2): AMP1 + Gemini 4 Argon 85.6% (95% CI 83.5–87.5); + Opus 5.5 82.8%. Leaderboard: SenseNova-RoboRSI 57.1%, Lakeside 51.0%, best VLA (BiMind v0.5) 49.2%, best WAM (FLUX 3 Action) 42.9%. Astranomy (another agentic system) 74.8%.
- **CaP-Gym** (MuJoCo / BEHAVIOR; Sec. 2A.1): LIBERO-PRO 95.2% (CaP-Agent0 18.2%, fine-tuned π0.5 34.9%, HarnessPAI 96.5% but not zero-shot-comparable); robosuite 100% over 700 episodes including bimanual (HarnessPAI 96.3%, human-written programs 82.6%); BEHAVIOR-1K 48/50.
- **RoboDojo** (42 bimanual tasks, two ARX X5 arms, RGB only; Sec. 2C): 26.4% zero-shot, 84.1% after practice; top leaderboard entry 68.9%.
- **Real robot** (Franka Research 3, 12 tasks × 9 trials; Sec. 2A.2, Table 1): AMP1 104/108 (96.3%), FLUX 3 Action 45.4%, π0.5 27.8%. Without error recovery 94/108 (Table S1).
- **The "twofold" claim:** not a phrase I found in the paper. It matches the RoboLab ratio (85.6 vs 49.2 and 42.9, about 1.7x and 2.0x) and the real-robot ratio (96.3 vs 45.4, about 2.1x). The paper's own framing is failure-rate reductions (about 15–20x real-world, 4.6x from memory on RoboDojo).
- **Simulation and real:** both.
- **Deformable or cloth tasks:** none found. Tasks are rigid objects, containers, doors, one wiping tool.
- **By model strength (Sec. 2D.1, Fig. 5A):** RoboLab success ranges from 12.8% (Qwen3.6-35B) to 85.6%. Opus 5.5 82.8%, Qwen3.8-Flash-Next 64.9%, Haiku 5.5 51.6%, Opus 4.5 35.2%. High reasoning adds 14.6 points for Opus 5.5 and 17.2 for Sonnet 5.5.
- **By sensing (Sec. 2D.3, Fig. 5C, Opus 5.5):** full inputs 82.8%; without perception tools 81.9%; RGB + calibration 81.1%; RGB only 75.8%; text descriptions only 36.8%. Haiku 5.5 with RGB only: 10.7%. Strong models tolerate poor sensing; weak ones do not.
- **Memory transfer (Fig. 4L–N):** Sonnet 5.5 reaches 47.2% with its own memory and 69.5% with memory written by Opus.

## 5. Failure modes and limits (as reported)

- **Speed:** real-robot average time to success 280 s, of which 211 s reasoning and 69 s motion; π0.5 62 s, FLUX 44 s (Table 1). Sec. 3B says the robot spends much of each episode waiting.
- **Cost:** about $1.39 per RoboLab episode with Opus 5.5 (S7).
- **No mid-trajectory reaction; quasi-static scenes only** (Sec. 3B). A slipping object can need a response before the next turn.
- **Genuine failures on RoboLab (S6):** 47 (Gemini) and 71 (Opus) of 1,200-per-variant totals: timeouts, dropped targets, collisions, instruction misreads. Most other failures are attributed to benchmark defects (object geometry/mass that defeats grasps, flaky verifiers).
- **Real-world:** collisions with table, bin walls and self, tied to calibration error and simplified geometry; cubes falling during a pour; a bowl rolling away (Sec. 2A.2).
- **Perception:** the scene model can merge touching objects, split one, or fill hidden parts wrongly (Sec. 4A.2).
- **Not for mission-critical deployment** (Sec. 3B).
- **Deformables, dexterous hands:** not discussed.

## 6. What transfers to our setup

1. **Command end-effector waypoints, not joint chunks.** *Stated in the paper* as the interface (Sec. 4A.3). *My inference:* our agent composing joint targets plus an IK helper is a lower-level interface than anything evaluated here; wrapping IK, interpolation and validation into one "timed TCP waypoints" call is the closest single change.
2. **Validate and refuse with reasons.** *Stated:* trajectories are checked and refusals returned with reason and step (Sec. 4A.3); the model repairs refused plans in 40% of episodes (Table S2).
3. **Give metric 3D in the robot frame.** *Stated:* fused point cloud, calibration, and projection helpers; dropping to text-only perception costs 46 points (Fig. 5C). *My inference:* for cloth, a helper returning cloth edge/corner points in base frame from depth would play the role their object meshes play.
4. **Return gripper opening after closing and after lifting.** *Stated:* the S3 agent detected slip from the gripper reading. *My inference:* a "closed on nothing vs. closed on something" check may be weaker for thin cloth than for a banana; a camera check that the cloth point moved with the gripper is the more likely usable signal.
5. **A grasp tool helps weak models and can hurt strong ones.** *Stated* (Sec. 2D.2, Fig. 5B). *My inference:* this is for rigid picks where the strong model's own grasps already work. Our agent has zero carried grasps, so it sits in the regime where an assistive routine helped; a scripted cloth pinch primitive is a reasonable test, kept optional so the agent can still see and diagnose failures.
6. **Model strength matters a lot.** *Stated:* 12.8% to 85.6% across models with the same harness; high reasoning is worth about 15 points for Opus 5.5 (Fig. 5A). *My inference:* a stronger model at high reasoning is likely to help planning and diagnosis, but the paper gives no evidence that it fixes cloth contact physics.
7. **Persistent memory of notes plus code, written by a separate reflection pass.** *Stated:* 26.4% → 84.1% on bimanual RoboDojo after 48 practice episodes per task; code-only 81.0%, notes-only 82.2% (Sec. 2C, Fig. 4). *My inference:* our sessions restarting without a kept skill library is the largest procedural difference from their best bimanual result; memory written by a stronger model also lifted weaker ones.
8. **Pause the simulator while the model thinks.** *Stated* (Sec. 4C). *My inference:* worth confirming ours does, since cloth held in a gripper can creep or slip during a long reasoning pause.
9. **No cloth evidence either way.** *My inference:* the human-demo replays succeeding 24/25 in our simulator show the grasp is physically achievable there; extracting the grasp approach pose, closing timing and lift speed from those demos into a primitive or into the agent's notes is not something this paper does, but it fits its memory mechanism.
