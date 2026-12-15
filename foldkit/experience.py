"""Read-only Train records. Images load on demand, independently of labels."""
import base64
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
import random
import zlib


def unpack_frame(data):
    from PIL import Image
    frame = json.loads(zlib.decompress(data))
    images = {}
    for camera, jpeg in frame.pop("jpeg").items():
        with Image.open(BytesIO(base64.b64decode(jpeg))) as im:
            images[camera] = {"dtype": "uint8", "shape": [im.height, im.width, 3],
                              "base64": base64.b64encode(im.convert("RGB").tobytes()).decode()}
    return dict(frame, images=images)


@dataclass
class Episode:
    meta: dict
    _read: object

    @property
    def revision(self):
        return self.meta["revision"]

    @property
    def success(self):
        return self.meta["reason"] == "success"

    @property
    def steps(self):
        return self.meta["steps"]

    def scores(self):
        return self.meta["diagnostics"]["scores"]

    def frame(self, step):
        if type(step) is not int or step not in self.meta["frames"]:
            raise ValueError("choose a recorded step from ep.meta['frames']")
        return unpack_frame(self._read(self.meta["id"], f"{step}.z"))

    def motion(self):
        return json.loads(self._read(self.meta["id"], "motion.json"))


class Dataset(list):
    @classmethod
    def open(cls, root):
        """Read a downloaded practice directory's experience/ without a bridge."""
        root = Path(root)
        def read(key, file):
            return (root / key / file).read_bytes()
        result = cls()
        for path in sorted(root.glob("*/meta.json")):
            meta = json.loads(path.read_text())
            if meta["id"] != path.parent.name:
                raise ValueError("inconsistent episode ID")
            # Older downloaded archives predate geometry IDs. Only the
            # operator has these private start files. Online data is enriched
            # by the bridge before it reaches the practice workspace.
            start = path.with_name("start.json")
            if "geometry_id" not in meta and start.is_file():
                from .train_variation import geometry_id
                meta["geometry_id"] = geometry_id(json.loads(start.read_text())["garment"])
            result.append(Episode(meta, read))
        return result

    def select(self, **fields):
        return Dataset(ep for ep in self if all(ep.meta[k] == v for k, v in fields.items()))

    def split(self, by="garment", fraction=0.2, seed=0):
        """Hold out complete groups. For geometry, sample within each category."""
        key = {"garment": "garment_id", "placement": "placement_id", "geometry": "geometry_id"}[by]
        if not 0 < fraction < 1:
            raise ValueError("need 0 < fraction < 1")
        groups = defaultdict(set)
        for ep in self:
            category = ep.meta["category"] if by == "geometry" else "all"
            groups[category].add(ep.meta[key])
        rng = random.Random(seed)
        held = set()
        for category in sorted(groups):
            ids = sorted(groups[category])
            if len(ids) < 2:
                continue  # Keep singleton categories in training.
            rng.shuffle(ids)
            held.update(ids[:max(1, min(len(ids)-1, round(len(ids)*fraction)))])
        if not held:
            raise ValueError("need two or more groups within at least one category")
        return tuple(Dataset(ep for ep in self if (ep.meta[key] in held) == flag)
                     for flag in (False, True))

    def coverage(self, feature="x_m", width=0.05):
        """Count distinct placements per physical bin, keeping repeated attempts separate."""
        if width <= 0:
            raise ValueError("width must be positive")
        groups = defaultdict(list)
        for ep in self:
            value = ep.meta["features"].get(feature)
            lower = None if value is None else math.floor(value / width) * width
            groups[ep.meta["category"], lower].append(ep)
        return [dict(category=cat, lower=edge, placements=len({e.meta["placement_id"] for e in eps}),
                     attempts=len(eps), outcomes=dict(Counter(e.meta["reason"] for e in eps)))
                for (cat, edge), eps in groups.items()]

    def sample(self, feature="x_m", width=0.05, seed=0):
        """Pick a known Train placement from a least represented observed bin."""
        bins = [b for b in self.coverage(feature, width) if b["lower"] is not None]
        if not bins:
            raise ValueError("no measured placements")
        rng = random.Random(seed)
        n = min(b["placements"] for b in bins)
        b = rng.choice([b for b in bins if b["placements"] == n])
        pool = {ep.meta["placement_id"]: ep for ep in self
                if ep.meta["category"] == b["category"] and feature in ep.meta["features"]
                and math.floor(ep.meta["features"][feature] / width) * width == b["lower"]}
        return rng.choice(list(pool.values()))


def evaluate(predictor, dataset, *, step, label=lambda ep: ep.success):
    """Classification on a fixed observation step. Labels never enter predictor inputs."""
    rows = []
    for ep in dataset:
        if step not in ep.meta["frames"]:
            continue
        prediction = predictor(ep.frame(step))
        rows.append(bool(prediction == label(ep)))
    return {"evaluated": len(rows), "skipped": len(dataset)-len(rows),
            "accuracy": sum(rows)/len(rows) if rows else None}


def fit_classifier(dataset, features, *, step, label=lambda ep: ep.success, penalty=1.0):
    """Fit a small standardized linear ridge classifier using NumPy on Train observations."""
    import numpy as np
    if penalty <= 0:
        raise ValueError("penalty must be positive")
    rows = [(features(ep.frame(step)), label(ep)) for ep in dataset if step in ep.meta["frames"]]
    if not rows:
        raise ValueError("no examples at that step")
    x = np.asarray([row[0] for row in rows], dtype=float)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected finite one-dimensional feature vectors")
    classes, ids = np.unique([row[1] for row in rows], return_inverse=True)
    if len(classes) < 2:
        raise ValueError("need at least two classes")
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1
    x = (x-mean)/std
    y = np.eye(len(classes))[ids]
    # Solve on the smaller axis for high-dimensional observations.
    if len(x) < x.shape[1]:
        weights = x.T @ np.linalg.solve(x @ x.T + penalty*np.eye(len(x)), y)
    else:
        weights = np.linalg.solve(x.T @ x + penalty*np.eye(x.shape[1]), x.T @ y)
    bias = y.mean(axis=0)

    def predict(frame):
        vector = np.asarray(features(frame), dtype=float)
        if vector.shape != mean.shape or not np.isfinite(vector).all():
            raise ValueError("feature vector differs from training data")
        return classes[np.argmax(((vector-mean)/std) @ weights + bias)].item()
    return predict
