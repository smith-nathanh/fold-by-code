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

Submit a list of 1–32 successive absolute joint targets with `next_obs = r.submit(obs["frame"], targets)`. Each target contains 12 radians, left arm followed by right. Within each arm the order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. Sending `[obs["joints"]]` requests the current measured pose for one step. Each target advances one environment step. To inspect a grasp, end the chunk at the point you want to see and save a wrist image from the returned observation. A done response contains the termination reason instead of cameras.

You may write and use Python helpers and read notes in `skills/`. During practice, save reusable helpers and their usage there. For a held-out trial, treat the supplied skills as read-only. Use only the public Robot interface for sensing and acting.
