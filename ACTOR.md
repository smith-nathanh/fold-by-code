Fold the single garment on the table. You have three cameras and two SO-101 arms. Work from this directory. Use Python from the terminal to import the robot client. This example reads a camera frame without moving anything.

```python
from laundry_robot import Robot
r = Robot()
obs = r.observe()
if not obs.get("done"):
    print(obs["step"], obs["remaining"], obs["joints"])
    r.photo(obs, "top", "top.png")
```

Open the PNG with your image-viewing tool. The other camera names are `left` and `right`. Each points outward from its wrist. A camera read returns the image for the paused observation. You can open another Python process and recover the same frame with `observe()`.

Submit a list of 1–32 successive absolute joint targets with `next_obs = r.submit(obs["frame"], targets)`. Each target contains 12 radians, left arm followed by right. Within each arm the order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. Sending `[obs["joints"]]` requests the current measured pose for one step. Each target advances one environment step. A done response contains the termination reason instead of cameras.

You can write, run, and revise your own code throughout the episode. Between submissions, the simulator waits while you inspect the results and decide what to do next.

During practice, anything you want available next time can go in `work/`. Choose the names, formats and layout yourself. Each held-out trial gets its own copy. Use only the public Robot interface for sensing and acting.

`target = r.ik(obs, "left", [0, 0, 0.01])` plans a 1 cm upward gripper displacement in that arm's base frame. The result is one absolute 12-angle target, ready to use in `submit`. Planning leaves the simulator paused. The solver preserves both gripper commands and the opposite arm and allows wrist orientation to change. It models position only; use measured joints and cameras to check actual motion, clearance and settling.
