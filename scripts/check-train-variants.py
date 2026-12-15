"""CPU check of Train USD layers. Requires NumPy and usd-core, no Isaac."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from pxr import Usd, UsdGeom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from foldkit.garment_geometry import deform_garment, factor_names
from foldkit.train_garment import write_rest_layer
from foldkit.train_variation import draw, geometry_id, validate_pool


def read_mesh(path):
    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    mesh = UsdGeom.Mesh.Get(stage, "/World/mesh")
    assert stage.GetDefaultPrim() == mesh.GetPrim().GetParent()
    assert np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3)
    return (np.array(mesh.GetPointsAttr().Get()), np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3))


def check(release):
    pool = json.loads((ROOT / "splits/train.json").read_text())["garments"]
    validate_pool(pool)
    groups = defaultdict(list)
    checked = 0
    with TemporaryDirectory() as tmp:
        for kind, names in pool.items():
            for name in names:
                info, = (release / kind.title() / name).glob("*.json")
                cfg = SimpleNamespace(**json.loads(info.read_text()))
                source = info.parent / Path(cfg.asset_path).name
                points, faces = read_mesh(source)
                geometry = sha256(points.tobytes() + faces.tobytes() + np.array(cfg.scale).tobytes())
                groups[geometry.digest()].append(name)
                for corner in product((.95, 1.05), repeat=5):
                    factors = dict(zip(factor_names(kind), corner, strict=True))
                    deform_garment(points, cfg.check_point, kind, factors, cfg.success_distance, faces)
                    checked += 1
                # Re-open real composed layers as the loader would, including
                # the reference to the underlying mesh and its face indices.
                for mode in ("pose", "shape"):
                    factors = draw(mode, kind, name, 100, pool)["factors"]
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
    print(f"Checked {checked} combinations of extreme factors and both USD modes for each Train asset.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: check-train-variants.py PATH/TO/objects/Challenge_Garment/Release")
    check(Path(sys.argv[1]).resolve(strict=True))
