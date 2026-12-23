"""Record clean extraction demonstrations without the simulator's private state.

NPZ schema 1 uses absolute simulation time and the station's world coordinates.
The 36 observations run at 10 Hz from 0.4 to 3.9 seconds. Fields include

* time_s, jaw_centers_m and jaw_forces_N (left and right XYZ, summed over cloth)
* basket_rgb, basket_depth_m, table_rgb and table_depth_m. RGB is uint8, axial
  depth is float32. Each view has pixel centers <view>_x_m and <view>_y_m.
  The visible height at a pixel is camera_z_m minus depth.

target_jaw_centers_m[i] gives the 30 future absolute XYZ targets for both
fingers from observation i up to and including observation i+1. The terminal
observation has no action. The solver, case, seed and controller identify the
capture and should be kept separate from policy inputs. For a single observed
pick, decision_index identifies the exact frame supplied to the controller.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .camera import CAMERA_Z, X, Y, observe
from .scene import Station


def export_demo(data, report, destination):
    """Write one scored trajectory as a compressed NPZ, returning its path."""
    if any("split" in item and str(item["split"]) != "train" for item in (data, report)):
        raise ValueError("only the train split may supply demonstrations")
    required = ("clean_transfer", "controlled_transfer", "geometry_ok")
    if "error" in report or any(report.get(flag) is not True for flag in required):
        raise ValueError("only verified clean transfers can be exported")
    metadata = {k: np.asarray(data[k]).item() for k in ("solver", "case", "seed")}
    # Original fixed-pinch captures predate both controller and decision_step.
    if "controller" in data:
        metadata["controller"] = np.asarray(data["controller"]).item()
    elif "decision_step" in data:
        raise ValueError("missing controller for observed pick")
    else:
        metadata["controller"] = "fixed"
    if any(k in report and report[k] != v for k, v in metadata.items()):
        raise ValueError("score and capture metadata differ")

    hz, observation_hz = 300, 10
    timeline = np.arange(round(3.9 * hz) + 1) / hz
    time, xyz, jaws, forces = (data[k] for k in ("time", "xyz", "jaws", "jaw_forces"))
    if (data["hz"] != hz or time.shape != timeline.shape
            or not np.allclose(time, timeline, rtol=0, atol=1e-6)):
        raise ValueError("expected a complete 3.9 second capture at 300 Hz")
    if (len(xyz) != len(time) or jaws.shape != (len(time), 2, 3)
            or forces.shape != (len(time), 2, 2, 3)
            or not all(np.isfinite(a).all() for a in (xyz, jaws, forces))):
        raise ValueError("invalid positions or force readings")

    stride = hz // observation_hz
    frames = np.arange(round(.4 * hz), len(time), stride)
    if "decision_step" in data:
        match = np.flatnonzero(frames == data["decision_step"])
        if len(match) != 1:
            raise ValueError("the controller decision is outside the recording grid")
        metadata["decision_index"] = int(match[0])
    targets = jaws[frames[0]+1:].reshape(len(frames)-1, stride, 2, 3)
    demo = dict(metadata, schema_version=1, observation_hz=observation_hz, action_hz=hz,
                time_s=time[frames], camera_z_m=CAMERA_Z, jaw_centers_m=jaws[frames],
                jaw_forces_N=forces[frames].sum(axis=1), target_jaw_centers_m=targets)

    triangles, offsets, boxes, half = (data[k] for k in ("triangles", "offsets", "boxes", "finger_half"))
    # The second view spans the entire pad and overlaps the basket view.
    views = (("basket", X, Y), ("table", Station.landing + 1.5*X, 1.5*Y))
    for view, x, y in views:
        rgb = np.empty((len(frames), len(y), len(x), 3), dtype=np.uint8)
        depth = np.empty(rgb.shape[:-1], dtype=np.float32)
        for i, step in enumerate(frames):
            rgb[i], depth[i] = observe(xyz[step], triangles, offsets, boxes, jaws[step], half, x=x, y=y)
        demo.update({view+"_rgb": rgb, view+"_depth_m": depth, view+"_x_m": x, view+"_y_m": y})

    # Publish only complete episodes to dataset readers.
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "episode.tmp"
        with staged.open("wb") as file:
            np.savez_compressed(file, **demo)
        staged.replace(destination)
    return destination
