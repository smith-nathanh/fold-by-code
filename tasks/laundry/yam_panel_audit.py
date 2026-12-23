"""Measure post-release layer alignment and physical validity for sewn fixtures."""
import argparse
import json
import numpy as np

from .yam import station
from .yam_footprint import material_metrics, mirrored_pairs
from .yam_panels import laid_out
from .yam_score import diagnostics, geometry_ok, intrusion, strain


def inspect(data):
    xyz, rest, faces = data["xyz"], data["rest"], data["faces"]
    expected, topology, _ = laid_out(str(data["pattern"]))
    if (len(xyz) != 2650 or not np.array_equal(rest, expected) or not np.array_equal(faces, topology)
            or not np.allclose(data["time"], np.arange(1, 2651)*.002, rtol=0., atol=1.e-8)):
        raise ValueError("incomplete or unexpected garment episode")
    for name in ("xyz", "qpos", "wrench", "peak", "rigid_contacts"):
        if len(data[name]) != len(xyz) or not np.isfinite(data[name]).all():
            raise ValueError(name)
    tail = xyz[-100:]
    left, right = mirrored_pairs(rest)
    errors = np.linalg.norm(tail[:, left, :2]-tail[:, right, :2], axis=2)
    report = dict(pattern=str(data["pattern"]), geometry_stride=1,
                  arm_contact_steps=int(np.count_nonzero(data["rigid_contacts"])),
                  buffers_clear=bool((data["peak"] < [96, 128]).all()),
                  released=bool(abs(data["wrench"][-100:]).max() < .001),
                  height_mm=float(1000*np.ptp(xyz[-1, :, 2])),
                  max_motion_mm=float(1000*np.linalg.norm(tail-tail[0], axis=2).max()),
                  worst_p95_mm=float(1000*np.percentile(errors, 95, axis=1).max()))
    report.update(material_metrics(xyz[-1], rest, faces))
    report.update(strain(xyz, rest, faces))
    report.update(diagnostics(xyz, faces, data["offsets"]))
    report["box_intrusion_mm"] = 1000*intrusion(station(), data["qpos"], xyz, faces)
    report["geometry_ok"] = geometry_ok(report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("capture")
    args = parser.parse_args()
    with np.load(args.capture) as data:
        print(json.dumps(inspect(data), indent=2))
