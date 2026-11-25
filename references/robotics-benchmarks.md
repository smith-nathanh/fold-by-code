# Robotics benchmarks for manipulation and embodied control

November 2026 · A research guide for choosing an evaluation, with emphasis on tabletop arms, learned policies, and laundry.

**For this project, start with LeHome.** Its bimanual SO-101 setup, released specialist checkpoint and shared fold scorer make a paired comparison possible. ClothDojo is an alternative for simulated cloth-policy rollouts, and FolDeX gives a real-robot definition of a successful fold. To compare dual-arm learning methods across other tasks, start with RoboTwin 2.0. To compare coding agents across many robots, use Embodied First Exam. Each choice changes both what the system observes and what earns credit.

## Garment manipulation

| Benchmark | Setting | What you can measure | Source |
|---|---|---|---|
| ClothDojo | Bimanual simulation | Train on generated trajectories and test a policy in closed loop on flattening and folding across garments and initial configurations. A close match for a first simulation experiment. | [Project](https://clothdojo.github.io/) · [Paper](https://arxiv.org/abs/2611.01190) |
| LeHome Challenge | Simulation and physical SO-ARM101 hardware | Compare garment manipulation on the competition’s designated platform. The published environment, assets and challenge rules give a low-cost hardware project a common starting point. | [Challenge](https://lehome-challenge.com/2026/) · [Code](https://github.com/lehome-official/lehome-challenge) |
| FolDeX / FoldChallenge | Real robots | Retrieve a garment from a basket, flatten, fold and stack it. Held-out garments and controlled resets support comparisons. Read completion rate alongside fold quality and elapsed time. A mixed pile adds a separate test of whether the robot can isolate exactly one item. | [Paper](https://arxiv.org/abs/2609.10243) · [Evaluation platform](https://ai.midea.com/#/fold-challenge) |
| ICRA Cloth Competition | Real bimanual robot | Select a second grasp on hanging cloth to unfold it in the air. The dataset contains 679 unfolding demonstrations across 34 garments. Grasp success and spread after grasping diagnose different errors. | [Competition](https://airo.ugent.be/cloth_competition/) · [Paper](https://arxiv.org/abs/2508.16749) |
| Benchmarking Bimanual Cloth Manipulation | Physical protocols for different dual-arm rigs | Reproduce standardized towel-folding, tablecloth-spreading and dressing tests with graded difficulty and published quality criteria. Useful for comparing two grippers or two policies on your own table. | [Protocols and resources](https://ral-si.github.io/cloth-benchmark/) |
| GarmentLab | Simulation with a companion real-world benchmark | Study a broader range of garment interactions, including contact with rigid objects and the human body. Suitable when the research question extends beyond folding. | [Project](https://garmentlab.github.io/) · [NeurIPS paper](https://proceedings.nips.cc/paper_files/paper/2024/hash/15f80ec0fed53885d2ca6272edb96ede-Abstract-Conference.html) |

## General manipulation benchmarks

| Benchmark | Setting | Research question it answers | Source |
|---|---|---|---|
| RoboTwin 2.0 | Dual-arm simulation | How well does a policy coordinate two arms across 50 tasks and multiple robot embodiments? A useful general-purpose comparison for a two-arm setup. | [Task catalog and examples](https://robotwin-platform.github.io/doc/tasks/) |
| RoboDojo | Simulation and real hardware | Which capabilities break first across precision, memory, long sequences and novel instructions? The full release has 42 simulation and 18 real-world tasks. The board distinguishes agent submissions and documents protocol exceptions. | [Paper](https://arxiv.org/abs/2607.04434) · [Leaderboard and rules](https://robodojo-benchmark.com/leaderboard?bench=sim) |
| LIBERO / LIBERO-Plus | Tabletop simulation | LIBERO tests knowledge transfer across tasks. Plus adds seven controlled changes, including camera viewpoint, starting state and lighting. Pairing them helps distinguish nominal skill from robustness. | [LIBERO](https://libero-project.github.io/main.html) · [LIBERO-Plus](https://sylvestf.github.io/LIBERO-plus/) |
| CALVIN | Language-conditioned simulation | How far can the same policy get through a chain of five instructions? An early grasp or placement error can cause failure several steps later. The environment split matters when comparing results. | [Code, data and protocols](https://github.com/mees/calvin) |
| RLBench | Single-arm simulation | How well does a method learn new tasks given demonstrations? The original 100 hand-designed tasks come with motion-planner-generated demonstrations and predefined few-shot splits. | [Project](https://sites.google.com/view/rlbench/) · [Code](https://github.com/stepjam/RLBench) |
| ManiSkill 3 | GPU-parallel simulation | How do RL or imitation-learning methods compare under a fixed task, observation space and action interface? The framework supports scalable data collection and training. Report the specific environment and protocol. | [Code and environments](https://github.com/mani-skill/ManiSkill) |
| SimplerEnv | Simulation matched to specific real setups | Can simulation help select or diagnose a real-robot policy checkpoint? The reference setups include Google Robot and WidowX/Bridge. Transfer evidence applies to the robot, scenes and tasks evaluated. | [Code and setup descriptions](https://github.com/simpler-env/SimplerEnv) |
| RoboCasa365 | Kitchen simulation | How do atomic skills compose across household activities and new kitchens? The release has 365 tasks, 2,500 kitchen environments, and human and synthetic demonstrations. Check the exact leaderboard subset. | [Project and leaderboard](https://robocasa.ai/) |
| BEHAVIOR-1K | Household mobile manipulation in simulation | Can a robot finish an extended household activity involving navigation, object interaction and state changes? The catalog has 1,000 activities. The 2026 challenge specifies onboard RGB, depth and proprioception for policy inputs. | [Project](https://behavior.stanford.edu/) · [Challenge rules](https://behavior.stanford.edu/challenge/evaluation.html) |
| RoboArena | Distributed real-world evaluation on DROID hardware | Which of two policies performs better on an evaluator-selected task under the same local conditions? The paired design accommodates varied environments. | [Project, A/B viewer and evaluation access](https://robo-arena.github.io/) |
| RoboColosseum | Distributed real robots, including bimanual YAM, SO-101 and Franka | How do policies compare on physical hardware across sites? The Open Track uses pairwise comparisons. Choose the embodiment that matches the deployment question. | [Paper](https://arxiv.org/abs/2611.02497) · [LeRobot submission guide](https://huggingface.co/docs/lerobot/main/en/robocolosseum) |

## Coding agents, navigation and whole-body control

| Benchmark | What an episode tests | Source |
|---|---|---|
| Embodied First Exam | A coding agent can control the robot directly, write a controller or train a policy. Standard mode provides sensor observations, privileged mode allows simulator state and resets, and realtime mode keeps physics running while the agent reasons. Cite the release, subset and mode. The RoboARC suite has cloth flattening and folding tasks. | [Paper](https://arxiv.org/abs/2611.12177) · [Suite catalog](https://www.embodied-first-exam.ai/suites/) |
| Habitat 3.0 | Social navigation and collaborative rearrangement in household environments. Useful when mobility or coordinating with another actor is central. | [Project and benchmark tasks](https://aihabitat.org/habitat3/) |
| HumanoidBench | Whole-body locomotion and manipulation in simulation with a dexterous humanoid. Useful for high-dimensional RL and hierarchical control. | [Project](https://humanoid-bench.github.io/) |

## What retired after GPT-6.2 Astra scored 97%?

Robocurve announced that GPT-6.2 Astra running in Codex scored **97% across 120 physical trials on RoboDojo-RC Tier 1** and that Robocurve was retiring this evaluation. Tier 1 consists of the six easiest tasks from its initial tests of 18 real-world tasks. Robocurve adapted the setups and uses partial credit for progress. Its earlier run of the same model in its own harness scored **65.7%**. Capping a pen illustrates the difference between progress and full task success: the reported Codex run finished 12 of 20 pen trials. [Robocurve’s announcement, indexed mirror](https://teapawt.net/robocurve/reposts) · [Robocurve’s selection and scoring protocol](https://robocurve.org/opus-5-5-robodojo-rc-tier-1/) · [Comparison of the two harnesses](https://fourweekmba.com/ai-gpt-6-2-astra-scores-97-on-real-robot-tests-via-codex/)

The original RoboDojo team maintains a separate sim-and-real benchmark. Its public board recorded new entries on November 22. The retirement announcement describes Robocurve’s own future evaluations. [Original RoboDojo leaderboard](https://robodojo-benchmark.com/leaderboard?bench=sim)

## Reading scores for your own experiments

Record the initial conditions, held-out objects, hardware, sensor access, action interface, task subset, attempt count, time limit, retries and interventions. Distinguish binary success, mean progress and pairwise preference. On a mixed laundry load, report the fraction of loads finished without intervention alongside per-garment success and elapsed time. A robot that folds four of five garments has a per-garment success rate of 80% on that load, yet still needs a person to finish it. A benchmark audit documents how shortcuts, evaluation splits and statistical uncertainty can affect apparent gains on common manipulation suites. [Benchmark audit](https://arxiv.org/abs/2606.04233)
