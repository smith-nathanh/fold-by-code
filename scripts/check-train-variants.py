"""CPU checks of Train USD layers and projected shapes. Requires NumPy and usd-core."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foldkit.experience import Dataset
from foldkit.garment_geometry import MeshDistortion, _deform, deform_garment, factor_names
from foldkit.scene import Scene, decode_depth
from foldkit.train_garment import write_rest_layer
from foldkit.train_variation import draw, geometry_id, validate_pool


def read_mesh(path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    mesh = UsdGeom.Mesh.Get(stage, "/World/mesh")
    assert stage.GetDefaultPrim() == mesh.GetPrim().GetParent()
    assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
    return (np.array(mesh.GetPointsAttr().Get()), np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3))


def assets(release, pool):
    for kind, names in pool.items():
        for name in names:
            info, = (release / kind.title() / name).glob("*.json")
            cfg = SimpleNamespace(**json.loads(info.read_text()))
            source = info.parent / Path(cfg.asset_path).name
            points, faces = read_mesh(source)
            yield kind, name, cfg, source, points, faces


def train_pool():
    pool = json.loads((ROOT / "splits/train.json").read_text())["garments"]
    validate_pool(pool)
    return pool


def check(release):
    pool = train_pool()
    groups = defaultdict(list)
    checked = 0
    with TemporaryDirectory() as tmp:
        for kind, name, cfg, source, points, faces in assets(release, pool):
            geometry = sha256(points.tobytes() + faces.tobytes() + np.array(cfg.scale).tobytes())
            groups[geometry.digest()].append(name)
            for corner in product((.95, 1.05), repeat=5):
                factors = dict(zip(factor_names(kind), corner, strict=True))
                deform_garment(points, cfg.check_point, kind, factors, cfg.success_distance, faces)
                checked += 1
            # Re-open real composed layers as the loader would, including
            # the reference to the underlying mesh and its face indices.
            shape = draw("shape", kind, name, 100, pool)["factors"]
            cases = {"pose": draw("pose", kind, name, 100, pool)["factors"],
                     "shape": shape, "shape-10": proportions(shape, 10)}
            if kind == "top_short":
                cases["narrow-10"] = narrow_shirt(.10)
            for mode, factors in cases.items():
                out = Path(tmp) / f"{name}-{mode}.usdc"
                distances = write_rest_layer(source, out, kind, cfg, factors)
                actual, topology = read_mesh(out)
                expected, thresholds = deform_garment(
                    points, cfg.check_point, kind, factors, cfg.success_distance, faces)
                np.testing.assert_array_equal(actual, expected.astype(np.float32))
                np.testing.assert_array_equal(topology, faces)
                np.testing.assert_allclose(distances, thresholds)
                assert not np.array_equal(actual, points)
    predicted = defaultdict(list)
    for names in pool.values():
        for name in names:
            predicted[geometry_id(name)].append(name)
    assert sorted(predicted.values()) == sorted(groups.values()), "update Train geometry aliases"
    print(f"{sum(map(len, groups.values()))} Train IDs, {len(groups)} distinct rest meshes and scales")
    for names in groups.values():
        if len(names) > 1:
            print("Shared geometry:", ", ".join(names))
    print(f"Checked {checked} extreme combinations and reopened original and candidate variation layers.")


def proportions(factors, percent):
    """Pair each draw with the same signed deviations at a new proportion range."""
    return {key: value if key == "size" else round(1 + (value - 1) * percent / 5, 6)
            for key, value in factors.items()}


def narrow_shirt(delta):
    """A coordinated change at original size, keeping sleeve width fixed."""
    return dict(torso_width=1 - delta, torso_length=1 + delta, sleeve_length=1 - delta)


def aspect(xy):
    width, length = np.diff(np.percentile(xy, [.6, 99.4], axis=0), axis=0)[0]
    if not np.isfinite([width, length]).all() or min(width, length) <= 0:
        raise ValueError("invalid silhouette")
    return float(width / length)


def projected(points, scale, kind, yaw):
    # Rest vertices, viewed from above. The drop, settling and camera sampling
    # are absent. Use recorded frame zero to measure this approximation's error.
    angle = np.deg2rad(yaw + (90 if kind.startswith("pant_") else 0))
    c, s = np.cos(angle), np.sin(angle)
    return aspect((points * scale)[:, :2] @ np.array([[c, s], [-s, c]]))


def recorded(archives, pool):
    """First physical attempt per varied Train placement, using E012's depth crop."""
    by_name = defaultdict(list)
    seen = set()
    for folder in archives:
        episodes = Dataset.open(folder)
        if not episodes:
            raise ValueError(f"no archived episodes in {folder}")
        for ep in sorted(episodes, key=lambda e: e.meta["episode"]):
            m = ep.meta
            if ep.steps == 0 or m["placement_id"] in seen:
                continue
            start = json.loads((folder / m["id"] / "start.json").read_text())
            recipe = start.get("train_variant")
            if not recipe or recipe["mode"] != "shape":
                continue
            name, kind = start["garment"], start["kind"]
            if recipe != draw("shape", kind, name, start["seed"], pool):
                raise ValueError(f"cannot reproduce Train recipe for {name} seed {start['seed']}")
            xyz, _ = Scene(m["scene"]).cloud(decode_depth(ep.frame(0)["depth"]), 1)
            x, y, z = xyz.T
            crop = (z > .524) & (z < .56) & (y > -.191) & (abs(x) < .34)
            by_name[name].append((recipe, aspect(xyz[crop, :2])))
            seen.add(m["placement_id"])
    if archives and not seen:
        raise ValueError("no physical shape-variation starts found")
    return by_name


def summarize(kind, values):
    ratios = [v for v in values if v is not None]
    result = dict(trials=len(values), rejected=len(values) - len(ratios))
    if ratios:
        result.update(zip(("min", "p05", "median", "p95", "max"),
                          np.round(np.percentile(ratios, [0, 5, 50, 95, 100]), 5).tolist()))
        if kind == "top_short":
            result.update(below_095=sum(v < .95 for v in ratios),
                          below_090=sum(v < .90 for v in ratios))
    return result


def measure(kind, cfg, points, faces, factors, yaw, percent):
    args = points, cfg.check_point, kind, factors, cfg.success_distance, faces
    try:
        # The 15% candidate is offline only. Never send it to the simulator.
        if percent == 15:
            mesh, _ = _deform(*args, proportion_limit=.15)
        else:
            mesh, _ = deform_garment(*args)
    except MeshDistortion:
        return None
    return projected(mesh, cfg.scale, kind, yaw)


def coordinated_shirts(cfg, points, faces):
    """One profile per strength, viewed at every integer yaw from -5 to +5."""
    results = {}
    for percent in (5, 7.5, 10):
        mesh, _ = deform_garment(points, cfg.check_point, "top_short",
                                 narrow_shirt(percent / 100), cfg.success_distance, faces)
        ratios = [projected(mesh, cfg.scale, "top_short", angle) for angle in range(-5, 6)]
        results[f"{percent}%"] = [round(min(ratios), 5), round(max(ratios), 5)]
    return results


def coverage(release, archives, seeds=range(401, 601)):
    """Vary proportions only. Keep all geometry checks, including at 15% offline."""
    pool = train_pool()
    history = recorded(archives, pool)
    report = dict(seed_range_inclusive=[seeds[0], seeds[-1]], categories={})
    for kind, names in pool.items():
        observed = [ratio for name in names for _, ratio in history[name]]
        category = report["categories"][kind] = {"observed": summarize(kind, observed)}
        samples = defaultdict(list)
        paired = defaultdict(list)
        corners = defaultdict(list)
        errors = []
        for _, name, cfg, _, points, faces in assets(release, {kind: names}):
            draws = [draw("shape", kind, name, seed, pool) for seed in seeds]

            model = kind, cfg, points, faces
            if kind == "top_short":
                category.setdefault("coordinated_min_max", {})[name] = coordinated_shirts(cfg, points, faces)
            for percent in (5, 10, 15):
                spread = percent / 100
                for corner in product((.95, 1.05), *[(1 - spread, 1 + spread)] * 4):
                    factors = dict(zip(factor_names(kind), corner, strict=True))
                    corners[percent].append(measure(*model, factors, 0, percent))
                for recipe in draws:
                    factors = proportions(recipe["factors"], percent)
                    samples[percent].append(measure(*model, factors, recipe["yaw_deg"], percent))
                for recipe, actual in history[name]:
                    factors = proportions(recipe["factors"], percent)
                    ratio = measure(*model, factors, recipe["yaw_deg"], percent)
                    paired[percent].append(ratio)
                    if percent == 5:
                        if ratio is None:
                            raise ValueError(f"original shape failed validation for {name}")
                        errors.append(abs(actual - ratio))
        if errors:
            category["baseline_absolute_error"] = dict(mean=round(float(np.mean(errors)), 5),
                                                       max=round(max(errors), 5))
        for percent in (5, 10, 15):
            category[f"{percent}%"] = {
                "corners": summarize(kind, corners[percent]),
                "sample": summarize(kind, samples[percent]),
                "matched": summarize(kind, paired[percent]),
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="path to objects/Challenge_Garment/Release")
    parser.add_argument("--coverage", action="store_true", help="compare projected Train shapes at ±5/10/15%%")
    parser.add_argument("--experience", nargs="+", type=Path, help="Train experience directories to compare")
    args = parser.parse_args()
    if args.experience and not args.coverage:
        parser.error("--experience requires --coverage")
    release = args.release.resolve(strict=True)
    if args.coverage:
        print(json.dumps(coverage(release, args.experience or []), indent=2))
    else:
        check(release)
