# One-shirt extraction with two YAM arms

[Benchmark guide](../tasks/laundry/extraction/README.md) · [Controller contract](../tasks/laundry/extraction/TASK.md) · [Practice replay](../media/yam-extraction-v1.mp4) · [Score](yam-extraction-v1.json)

The first question is whether a coding agent can improve single-garment
extraction from new two-shirt drops. Both policies get the same camera and
robot state interface, motion budget, solver settings and 20 held-out loads.
The reference is the raised-release edge controller. A candidate starts
from its source and receives feedback during practice only. Freeze it
before scoring either policy on the held-out set.

## Load selection

The CPU [drop screen](yam-extraction-screen.csv) accepted 100 of 125
practice candidates and 20 of 25 test candidates. All 30 rejected loads
exceeded the per-shirt strain limit while settling. The order of the
[accepted seeds](../tasks/laundry/extraction/loads.json) is fixed. The
screen evaluated the drops alone. No held-out extraction score was used.

## Development checks

The first unscreened probe (seed 1000) extracted a shirt. During the drop,
the other shirt reached 19.15% peak p99 absolute strain, above the 15%
per-shirt limit. This seed failed the initialization screen. Its transfer
cannot supply a demonstration. This is why the experiment reports placement
and geometry separately.

Practice ID 0 (seed 1001) ran with the standalone reference controller in
the policy sandbox. The left hand grasped the blue shirt and released it
on the work surface. The orange shirt remained inside. The right arm stayed
parked. The capture was scored from the original continuous trajectory
after checking all nine submitted endpoints against recorded commands.

| Check | Result |
|---|---:|
| Observed motion | 10 s plus 0.6 s drop and 0.2 s final hold |
| Geometry frames audited | 5,400 |
| Continuous opposing jaw contact crossing the rim | 290 ms |
| Minimum cloth height above the exit wall | 4.85 mm |
| Peak p99 absolute strain on the two shirts | 11.91% and 11.61% |
| Detected arm contacts, cloth crossings or box/capsule intrusions | 0 |

This is one passing practice run. It establishes that the reference can
meet the extraction criteria. No success rate on new loads or advantage
for an agent-written policy follows from this example. A heap on the table
can pass extraction. Spreading, folding and stacking need separate checks.

## Training-data check

**Historical export only.** Exclude all 100 pairs from training. The [subsequent force audit](yam-fidelity/README.md) found an 82.4% weight-normalized error during suspension. The archived score retains its original flags for reproducibility. The current exporter refuses this recording.

The baseline used one camera observation to plan nine moves. Reconstructing
at 10 Hz produced 100 observation/action pairs, about 251 MiB locally. The
first RGB-D and robot observation matched the live input exactly. Joining
the future command arrays reproduced all 5,000 interpolated targets exactly,
with no gaps or repeated ticks. These are samples from one trajectory.
