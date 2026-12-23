# Dual YAM extraction benchmark v1

Can a controller lift just one shirt out of a basket and release it on
the table? Both shirts stay in the simulation. The other shirt must stay
inside the basket even during the lift. The [agent brief](TASK.md) defines
the input, motion limits and scoring rules. See the [practice replay and score](../../../experiments/yam-extraction-v1.md).

## Try one load

Run from the fold-by-code root on macOS. Follow the [CPU and YAM setup](../README.md)
first. The simulator uses CPU MuJoCo and Newton VBD. Generated controllers
run with the macOS sandbox and a separate Python environment. The launcher
stops if it cannot apply the sandbox. Run from a normal terminal if another
sandbox blocks nesting. Keep the Python environment and YAM assets fixed.

```sh
export CUDA_VISIBLE_DEVICES=""
py=results/laundry-cpu/bin/python
bench=tasks.laundry.extraction
"$py" -m "$bench.agent" results/yam-agent --check
"$py" -m "$bench.run" practice results/yam-practice --indices 0
"$py" -m tasks.laundry.yam_render results/yam-practice/000/trajectory.npz results/yam-practice/000/replay.mp4
```

The check verifies the local ChatGPT login, CLI flags, model asset and
sandboxed NumPy process without a model call. You can skip it for direct
policy trials. The optional MP4 command requires FFmpeg. A ten-second
rollout can take roughly ten minutes on a laptop. Allow about 50–80 MB per
trial plus decision samples. Use a fresh result directory per configuration.
No command here submits remote simulation or GPU jobs.

The default policy is the raised-release version of the existing
[edge transfer](../yam_policy.py). Generate an editable standalone copy
and run it through the same sandbox with these commands.

```sh
"$py" -m "$bench.run" starter results/my-policy.py
"$py" -m "$bench.run" practice results/my-practice --policy results/my-policy.py --indices 0 1 2 --workers 2
```

## Give Codex a practice budget

```sh
"$py" -m "$bench.agent" results/yam-agent --budget 3 --turn-seconds 600
# Only the following line starts live Codex turns and consumes Codex allowance.
"$py" -m "$bench.agent" results/yam-agent --budget 3 --turn-seconds 600 --launch
```

The first command previews the budget. The second starts local Codex via
ChatGPT login with a temporary working directory, restricted filesystem,
offline shell and no SSH or cloud tools. The Codex client needs access to
the model service. Each turn can edit policy.py and notes.md, inspect past
submissions, and request one practice ID. The supervisor keeps the simulator,
split and score files outside the agent workspace. The supervisor runs
physics after Codex exits, so simulation time is separate from the turn limit.
Practice may repeat a load. The budget counts trials, not distinct loads.

Each next turn gets the history, previous observation, camera images,
diagnostics and a sheet of nine replay frames when available. It receives
no test results. The controller itself runs afresh on every decision with
camera and robot observations only. It cannot read the project or make
network connections. Its only output is a JSON action list.

Resume with the same command. A persisted request is reused. A started
trial interrupted without a score consumes its slot. If a Codex turn
fails before submitting, fix the CLI issue and resume. CLI logs are under
the run directory. The final submitted and attempted policy is copied to
`frozen.py`, even if it fails. Review `history.json` and `final.json` before
the held-out comparison. The agent may stop early or resubmit a prior version.

## Compare on the held-out loads

Run this only once the candidate is frozen. Both commands evaluate the
same 20 IDs, one trial per load and policy. A test run cannot select a
subset. Use `--workers` to bound concurrent CPU trials. Repeat an interrupted
command with exactly the same policy and directory. Completed scores are
reused, including controller errors. An incomplete trajectory is preserved
under a partial directory and replayed from the start with the same policy.

```sh
"$py" -m "$bench.run" test results/yam-reference-test --workers 2
"$py" -m "$bench.run" test results/yam-candidate-test --workers 2 --policy results/yam-agent/frozen.py
"$py" -m "$bench.compare" results/yam-reference-test results/yam-candidate-test
```

Compare requires a complete pair with matching split, version, seed and
policy hashes. Report success out of 20, with both, neither and the
one-sided wins. Keep test data out of subsequent development. Public
seed lists enable reproducibility. Separate result directories cannot
prevent an operator from reusing a test set.

## What the score means

- **Separated** means both meshes started inside. One whole mesh reached
  the shared work area with table support and no hand load for the last
  200 ms. Every vertex of the second mesh stayed inside from action start.
- **Controlled** also requires nonnegative clearance above the exit wall
  and at least 50 ms of continuous opposing jaw reaction while traversing
  the wall from inside to outside. The pinch site must be within 40 mm of
  the transferred garment, within 60 mm of the wall centre in x, above
  the rim and registering at least 1 mN on each side.
- **Success** also requires full 500 Hz checks for collisions, cloth
  crossings, intrusions, buffer limits and per-shirt strain. See
  [score.py](score.py). An invalid plan or timeout counts as a failure.
  A grasp sensor proxy cannot prove physical grip stability. These
  discrete checks can miss events between ticks or coplanar overlap.

## Recordings and demonstration candidates

Each trial stores policy.py, score.json and trajectory.npz. The latter
includes privileged geometry for audit and replay. **Training export is paused.**
The [physics review](../../../experiments/yam-fidelity/README.md) disqualified
the historical example. A successful practice trial saves decision samples
in `candidate/` for inspection. Each
`candidate/NN.npz` records the pre-action observation plus `ticks` (segment
durations at 500 Hz) and `targets` (N × 2 × 5). The cadence is one sample
per nonempty decision. A single open-loop plan produces just one example.
The held-out runner never exports demonstrations.

```python
import numpy as np
from tasks.laundry.extraction.worker import unpack

with np.load("results/yam-practice/000/candidate/00.npz", allow_pickle=False) as data:
    view = unpack(data)
    plan = list(zip(data["ticks"] / 500, data["targets"]))
```

The supervisor maintains [review.json](../../../experiments/yam-fidelity/review.json)
outside the controller workspace. A capture requires matching trajectory and policy
hashes, benchmark, seed, index, and explicit passing contact, force, convergence
and replay reviews. Unknown entries fail closed. Historical `demo` flags provide
no approval. The exporter rechecks eligibility at export time, including for
samples reviewed after the run. Old exports remain on disk and must be excluded.

Once approved, reconstruct intermediate camera observations at 10 Hz.
The exporter checks the policy and trajectory hashes, practice provenance,
timing and the first live observation. It publishes the folder only after
all samples are ready. Each NPZ contains the same observation fields and
`future_commands`, up to 50 successive interpolated Cartesian commands
at 500 Hz. Concatenating these arrays covers every controller tick exactly
once. The last array can be shorter. The initial drop and final automatic
hold are excluded. Keep the separate metadata file out of the policy input.

```sh
"$py" -m "$bench.export" results/yam-practice/000 results/yam-10hz-000
```

These examples still need physical validation before hardware use. The
cameras are ideal, the shirts share a small pattern and their colours follow
drop order. This tests generalization to new drops of the same shirts.
It does not measure transfer to unfamiliar garments, tangled real laundry,
folding or physical hardware.

## Reproduce the split

[loads.json](loads.json) assigns zero-based practice and test IDs to seeds.
The loader varies each shirt's pleats, bend, yaw and translation. It settles
both for 300 ticks using eight VBD iterations. Scan seeds from 1000 and 2000
respectively in ascending order until 100 and 20 starts pass. Require both
shirts inside during the final 100 ticks, no arm contact or buffer overflow,
peak edge ratio at most 2.5 and peak p99 absolute strain at most 15% for
each shirt during the drop. The screen uses no controller outcomes. More
expensive geometry checks run during scoring. Never replace a load based
on its extraction result.

```sh
"$py" -m "$bench.loads" results/yam-v1-screen --workers 4
diff tasks/laundry/extraction/loads.json results/yam-v1-screen/loads.json
"$py" -m unittest discover -s tests -p 'test_laundry*.py'
```
