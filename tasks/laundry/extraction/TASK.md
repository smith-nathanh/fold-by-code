# Extract one shirt

Develop a reusable autonomous policy in policy.py. Two loose small shirts
start together. Move one whole shirt to the shared work surface. Keep the
other entirely inside the basket throughout. Release without disturbing it.
Either shirt counts. Starts vary in pose and pleating. Generalize to new
loads. Use only observations, NumPy and math. No external access or simulator
code. You choose the approach, changes and practice IDs.

Read history.json, notes.md and the latest previous/ feedback if available.
The starter is a working example of the interface. If previous/start.npz
exists, explore it offline using the supplied worker.unpack with np.load.
previous/ also contains camera images, scores, and a sampled replay sheet
when available. Full simulation happens outside this workspace after your turn.
Save your policy and notes and write request.json containing {"index": 0}
with an integer practice ID 0..99 of your choice. Each request costs one
attempt including invalid actions. To finish early write {"finish": true}.
Your last tested source will be frozen. You may restore a file from archive/
and resubmit it. Never hardcode load identities or access other files.

## Interface

act(view, step) returns a list of (duration_seconds, target) pairs. Return []
to stop. The worker restarts on each decision, step starts at 0 and increments
per list. Each target has two rows, left then right. Each row is world x,y,z
of the downward pinch centre in metres, jaw opening [0,.095] in metres,
and wrist joint angle in radians. Keep unused rows at view["command"].
Both arms interpolate smoothly and move simultaneously. All intermediate
joint poses must be feasible. Durations are positive multiples of .002.
At most 12 decisions, 48 moves and 15 seconds total. A final .2 s hold
is automatic. No printing, files, networking or subprocesses during act.
Return JSON-compatible numbers or NumPy arrays within 64 KiB. Each
decision has 8 CPU seconds and 12 wall seconds including Python startup.

view has time in seconds, measured qpos and qvel (two groups of six arm
joints and two jaws), command (2x5) and cameras (overhead, left, right).
Each camera has rgb (H,W,3 uint8), depth (optical z metres, zero missing),
intrinsics, world_from_camera and points(u,v) for NumPy pixel columns and
rows. World z is up. Basket inside x [-.79,-.45], y [-.34,.04], floor
z=.01, rim z=.12. Table z=0, scoring area |x|<=.43, |y|<=.35. Bases
x=±.35, y=-.30. Jaw orientation depends on both arm pose and wrist angle.

Separation requires full support on the work surface and no hand contact
over the final .2 s. Controlled transfer also requires a pinch near the
shirt across the rim for at least 50 ms and nonnegative exit clearance.
Success requires controlled transfer, no rigid contacts, crossings or
buffer overflow, intrusions below 3 mm and both garments within strain
limits (peak edge ratio 2.5, peak p99 absolute strain .15). Scores are
post-trial diagnostics only.
