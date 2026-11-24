# How Inspect Robots works

Inspect Robots is Robocurve’s open-source **experiment runner for robot controllers**. Give it a task, a controller, and a compatible robot or simulator. It runs the trial and records what the controller saw, which actions it issued, and how the task was scored. In a simulated laundry experiment, LeHome would supply the arms, cameras, garment, and physics. Inspect could organize repeated attempts using different controllers. [Official overview](https://github.com/robocurve/inspect-robots#readme) · [Concepts guide](https://github.com/robocurve/inspect-robots/blob/main/docs/guide/concepts.md)

## Follow one trial

Suppose the instruction is “stand up all three bottles.” The **task** specifies the starting scene and how to score the outcome. The **embodiment** is the software connection to the robot and its world. It exposes the available observations and accepts actions. The **policy** is whatever chooses the next action. A trained neural network and a coding agent can both fill that slot if they speak the embodiment’s action format. [Concepts guide](https://github.com/robocurve/inspect-robots/blob/main/docs/guide/concepts.md)

```mermaid
flowchart TD
    R["Inspect starts a trial"] --> E["Embodiment prepares the scene"]
    E -->|"Camera images and robot state"| P["Policy chooses an action"]
    P -->|"Motion commands"| M["Robot or simulator moves"]
    M -->|"Next observation"| P
    M -->|"Trial ends"| G["Task scorer grades outcome"]
    G --> L["Inspect saves score and run log"]
```

With Robocurve’s standard language-model agent, a **policy adapter** turns the robot’s controls into tools the model can call. In the bottle test, Astra could inspect the scene, issue a `move_to` command for one or both arms, then see the result before its next decision. It could also declare completion or give up. A trained action policy can instead return several successive targets in one prediction. Inspect can record the configuration, actions, agent transcript, and grader scores. When frame recording is enabled, the run viewer shows the camera images alongside those decisions. [Agent interface](https://github.com/robocurve/inspect-robots#drive-the-robot-with-an-llm) · [Example of a real agent transcript](https://openai.robocurve.org/stationerybench/runs/transcripts/rig-4_ee404b15)

## What changed when Robocurve used Codex?

**RoboDojo-RC Tier 1** supplied the six physical tasks. **GPT-6.2 Astra** was the model in both conditions. The article’s use of “Inspect Robots” refers specifically to running Astra through the standard robot-agent tools in that experiment. The wider Inspect framework supports other policies and tool interfaces. [Robocurve’s comparison](https://robocurve.org/blog/codex-vs-inspect-robots/) · [Policy plugins](https://github.com/robocurve/inspect-robots#generate-robot-policy-code-with-cap-x)

| How Astra acted | What a model turn could do | Mean score over 120 attempts per setup |
|---|---|---|
| Standard Inspect agent | Issue a preset movement command, then wait for another model turn. The original limit was 40 calls. | 66% |
| Codex coding agent | Write motion and gripper functions and run several movements together. There was no model-call cap. | 97% |

Those percentages include partial credit. To probe the difference, researchers copied the Codex-written tools into Inspect and added action batching. On the bottle task with the same 200-call allowance, original Inspect stood up all three bottles in **5 of 10** trials. Modified Inspect did it in **10 of 10**. The study changed several tool behaviors together, so the contribution of batching alone remains open. [Experiment and results](https://robocurve.org/blog/codex-vs-inspect-robots/)

## Where it fits in the laundry project

**First, run Ilia’s policy in LeHome.** His released project already includes the simulator evaluation workflow for his checkpoint. It gives us a folding reference and a way to check the setup before adding a new controller. [Ilia’s code and evaluation instructions](https://github.com/IliaLarchenko/lehome_solution)

**Second, let rho-agent control the same simulated arms and carry skills into later trials.** Rho-agent needs access to the camera images, joint state, and arm commands. Its Python workspace can hold functions from earlier attempts. In an Inspect-based setup, rho-agent would fill the policy slot and a LeHome embodiment adapter would translate between Inspect’s interface and LeHome’s observations and actions. LeHome’s fold criterion would supply the score.

**When would Inspect help?** Use it if a common runner, comparable logs, and visual replay would save work across controllers. Robocurve lists an Isaac Lab simulation adapter. I found no documented ready-made LeHome configuration, so its support for LeHome’s dual-arm actions, camera mapping, reset behavior, and fold scoring would need verification. For the first policy run, Ilia’s existing evaluation workflow is the simpler starting point. [Supported embodiments](https://github.com/robocurve/inspect-robots#supported-embodiments)
