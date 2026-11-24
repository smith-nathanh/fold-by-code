# How could a laundry robot get better with each garment?

Research idea · November 24, 2026

The long-term goal is to put a basket of laundry on a table and have two arms separate, spread, fold, and stack the garments. One tractable piece is folding a single shirt. First, run a trained folding policy in LeHome simulation. Second, run rho-agent in the same environment and let it carry its own Python skills and notes into subsequent trials. A separate meta-agent is a third idea, deferred until the first two approaches have been explored.

## What might the agent discover?

Imagine the right gripper closes over a sleeve. The arm reaches its commanded pose and proceeds with the fold, leaving the cuff on the table. A successful motor command and a successful grasp are two different events. What evidence would have let the robot tell them apart in time?

An acting rho-agent could discover that a camera frame taken at closure is ambiguous, but two frames bracketing a short lift show whether the cuff moved with the gripper. It could write a Python function that synchronizes those observations, save a note about the camera angle where it works, and use the function on the next shirt. Another possibility is that gripper position alone is informative enough in some cases. These are examples of discoveries we would like to observe. The agent would receive the folding goal, camera access, and arm controls. The timing of the photos and the recovery sequence would be its choices.

The opportunity for speed comes from putting repeated work into local code. A future session might call a saved function once, receive a few relevant frames if the result is uncertain, and spend its next model call deciding how to proceed. That same check could become wasted work if it interrupts every easy grasp. A useful skill should earn its cost across a whole fold.

## Deferred idea for later: a separate reviewer

The simple version is a directory of Python functions with short Markdown notes that fresh rho-agent sessions can find. The acting agent writes a useful function once and carries it forward. The more ambitious version adds a separate session that reviews development traces across shirts, including failures. It can notice a pattern an individual actor missed, revise or retire a helper, and make the revised version available at the start of the next session. The model weights stay fixed.

There are two distinct choices here. **Who designs the skill?** The actor, a reviewer, or both. **How does a later actor call it?** An ordinary Python import or a named rho-agent tool can invoke exactly the same implementation. If actors find and use saved Python reliably, the project can keep that interface. If actors repeatedly overlook a useful skill, exposing it as a default tool becomes an experiment of its own.

## Closest existing examples

| System | What its authors actually did | What it contributes to this idea |
|---|---|---|
| EmbodiedEvo | On RoboDojo-Sim, agents develop Python skills and written lessons on a practice scene, then freeze them for fresh agents on unseen layouts. The released examples explicitly include verifying a grasp. [Paper](https://arxiv.org/abs/2610.18867) · [Browsable skill collection](https://github.com/Einsia/EmbodiedEvo#skills-and-lessons) | Closest precedent for carrying Python and Markdown forward. A strong baseline for deciding whether a separate reviewer adds anything. |
| Embodied-Harness | An Actor controls the robot while a separate Reflector reviews execution evidence and revises operational guidance. The authors report 82.4% success on RoboTwin 2.0 for the combined system. [Paper](https://arxiv.org/abs/2611.27689) | Closest precedent for separating acting and review. It leaves open whether a reviewer improves executable garment-handling tools over those saved by the actor. |
| ASPIRE | Inspects multimodal rollout traces, diagnoses failures, tests program repairs, and saves reusable guidance. It reports 31% success on unseen LIBERO-Pro Long tasks versus 4% for the prior methods in its comparison. [Project](https://research.nvidia.com/labs/gear/aspire/) · [Paper](https://arxiv.org/abs/2607.00272) | Closest precedent for learning across failures. Its results motivate testing a reviewer, while leaving the reviewer's incremental value for cloth open. |
| Waddle | Its developers describe a grasp skill created while flipping a package and later reused in a T-shirt-folding program. [Developer demonstration](https://www.youtube.com/watch?v=fGRYBtmzwoI) · [Architecture](https://www.waddlelabs.ai/research/introducing-waddle) | A concrete example of reuse across tasks. The demonstration does not quantify how often that skill transfers to unfamiliar garments. |
| Robocurve | Researchers put Codex-written motion tools and action batching into Inspect Robots. At the same 200-call ceiling, Astra stood all three bottles up in 10/10 trials with the changes and 5/10 with the original tools. [Experiment](https://robocurve.org/blog/codex-vs-inspect-robots/) | Human-mediated tool transfer worked on physical hardware. The experiment bundled several changes and did not test an autonomous reviewer. |
| The Harness | A local guard reacted to contact within two control ticks (80 ms) in a scripted test. The language model could resume when a program ended or needed help. [Paper](https://web.eecs.umich.edu/~stellayu/publication/doc/2026harnessCoRLL.pdf) | Closest mechanism to triggering a camera or checking a grasp at the moment it matters. Automatic discovery of the right trigger for cloth is a separate question. |

One caution comes from a 123-round simulated household study. An agent discovered an active-viewing skill when objects were outside its field of view. Its patches kept passing local tests, yet it never completed the target fridge-stocking task. For laundry, the final fold is the meaningful outcome. Better detection of missed grasps is valuable to the extent that it improves fold quality, completion, or time. [Study](https://arxiv.org/abs/2609.31760)

## First experiment with a trained policy

Ilia Larchenko started from successful demonstrations, improved a garment-folding policy with simulated rollouts and reinforcement learning, then adapted it to real hardware using demonstrations and human takeovers. His entry placed first online and second in the physical final. That is direct evidence on the target task, and the released simulation checkpoint gives the project a concrete reference. A simpler imitation policy such as ACT is another option. [Ilia’s report](https://arxiv.org/abs/2606.27163) · [Code](https://github.com/IliaLarchenko/lehome_solution) · [Simulation checkpoint](https://huggingface.co/IliaLarchenko/lehome_sim)

The two directions make different bets about what repeats. A policy can learn a coordinated motion that recurs across many folds. An agent library can capture decisions such as when to obtain another view or abandon a bad grasp. A hybrid becomes interesting if the two approaches handle different failures. For example, a policy could carry out routine folds and a coding agent could handle occasional recoveries. This remains an option alongside either standalone approach.

## A comparison that could change our minds

Start by running the trained policy on recorded garment IDs and starting poses. Then give rho-agent the same observations and arm controls. During practice, rho-agent can write and reuse skills across trials. To measure their value, compare fresh sessions on held-out shirts with either an empty library or a frozen copy of the actor’s accumulated skills.

Record completed folds and elapsed time per attempt, plus model calls and inference cost for rho-agent. LeHome’s existing evaluation loop is the starting point for both approaches.
