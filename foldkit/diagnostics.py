"""Per-episode telemetry. Never added to the live policy observation."""
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import zlib

from .png import decode_rgb
from .train_variation import geometry_id


def jpeg(image, size=None):
    from PIL import Image
    im = Image.fromarray(decode_rgb(image)).convert("RGB")
    if size:
        im.thumbnail(size)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def geometry(obs, scene):
    """Approximate reset footprint from above-table points in the central workspace."""
    import numpy as np
    from .scene import decode_depth
    from PIL import Image, ImageFilter
    xyz, _ = scene.cloud(decode_depth(obs["depth"]))
    x, y, z = xyz.T
    if not len(z):
        return {}
    levels, counts = np.unique(np.rint(z*1000), return_counts=True)
    height = z - levels[counts.argmax()]/1000
    central = (abs(x) < .45) & (abs(y) < .35)
    cell = .005
    grid = np.zeros((141, 181), dtype=np.uint8)
    i, j = np.rint(x/cell).astype(int)+90, np.rint(y/cell).astype(int)+70
    cloth = central & (height > .003) & (height < .06)
    grid[j[cloth], i[cloth]] = 1
    robot = central & (height >= .06)
    mask = np.zeros_like(grid)
    mask[j[robot], i[robot]] = 1
    grid[np.asarray(Image.fromarray(mask).filter(ImageFilter.MaxFilter(9))) > 0] = 0
    closed = Image.fromarray(grid).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    # Ignore disconnected edges of the robot and table.
    remaining = set(zip(*np.nonzero(np.asarray(closed))))
    largest = []
    while remaining:
        component = [remaining.pop()]
        for r, c in component:
            for neighbour in ((r-1,c), (r+1,c), (r,c-1), (r,c+1)):
                if neighbour in remaining:
                    remaining.remove(neighbour)
                    component.append(neighbour)
        if len(component) > len(largest):
            largest = component
    if len(largest) < 30:
        return {}
    points = (np.asarray(largest)[:, ::-1] - [90, 70])*cell
    w, h = np.ptp(points, axis=0)
    _, axes = np.linalg.eigh(np.cov(points.T))
    return dict(x_m=float(points[:, 0].mean()), y_m=float(points[:, 1].mean()),
                width_m=float(w), length_m=float(h), aspect=float(w/max(h, .001)),
                area_m2=len(points)*cell**2,
                axis_deg=math.degrees(math.atan2(*axes[::-1, -1])) % 180)


class Trace:
    def __init__(self, folder=None, pictures=False, sim_log=None):
        self.sim_log = sim_log
        self.log_start = None
        self.warning_counts = {}
        self.folder = folder
        self.pictures = pictures
        self.frames = []
        self.scores = {}
        self.motion = []
        self.targets = []
        self.thumbs = {}
        self.features = {}
        self.errors = []
        self.invalid = []
        self.scene = None
        self.last = None

    def observe(self, obs, facts):
        from .scene import Scene
        from .kinematics import gripper_pose, ARM_LIMITS
        step, q = obs["step"], obs["joints"]
        row = dict(step=step, joints=q, target=self.targets[-1] if self.targets else None)
        self.motion.append(row)
        self.last = obs
        if self.sim_log and step == 0:
            try:
                self.log_start = self.sim_log.stat().st_size
            except OSError:
                pass
        if self.folder and len(q) == 12:
            if facts and self.scene is None:
                try:
                    self.scene = Scene(facts)
                except (RuntimeError, ValueError, IndexError, TypeError):
                    pass
            if self.scene and step == 0 and obs.get("depth"):
                self.features.update(geometry(obs, self.scene))
            tips = {a: gripper_pose(q, a)[0] for a in ("left", "right")}
            row["grippers"] = {a: p.tolist() for a, p in tips.items()}
            if self.scene:
                row["grippers_world"] = {a: self.scene.to_world(a, p).tolist() for a, p in tips.items()}
            reach = max(math.hypot(*p[:2]) for p in tips.values())
            margin = min(min(x-lo, hi-x) for x, (lo, hi) in zip(q, ARM_LIMITS*2))
            self.features["reach_m"] = max(reach, self.features.get("reach_m", 0))
            self.features["limit_margin_rad"] = min(margin, self.features.get("limit_margin_rad", margin))
        if self.pictures and step % 30 == 0:
            self.thumbs[step] = jpeg(obs["images"]["top"], (240, 180))
        if self.folder and step % 10 == 0:
            self.save_frame(obs)

    def save_frame(self, obs):
        step = obs["step"]
        frame = {k: obs[k] for k in ("step", "depth", "joints", "wrist_cameras") if k in obs}
        frame["jpeg"] = {k: jpeg(v) for k, v in obs["images"].items()}
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / f"{step}.z").write_bytes(zlib.compress(json.dumps(frame).encode(), 1))
        self.frames.append(step)

    def capture_warnings(self):
        # Count known diagnostic types only. Raw simulator lines can identify a garment.
        if self.log_start is None:
            return
        try:
            with self.sim_log.open("rb") as stream:
                stream.seek(max(self.log_start, self.sim_log.stat().st_size - 65536))
                tail = stream.read(65536).lower()
        except OSError:
            return
        for token in ("physx error", "physx warning", "non-finite", "invalid transform", "unstable"):
            count = tail.count(token.encode())
            if count:
                self.warning_counts[token] = count

    def summary(self):
        pairs = list(zip(self.targets, self.targets[1:]))
        holds = sum(a == b for a, b in pairs)
        errors = [abs(x-y) for m in self.motion if m["target"] is not None
                  for x, y in zip(m["joints"], m["target"])]
        scores = list(self.scores.values())
        changes = [max(abs(a-b) for a, b in zip(prev["joints"], cur["joints"]))
                   for prev, cur in zip(self.motion, self.motion[1:])]
        result = dict(scores=scores, best_passed=max((sum(s["passed"]) for s in scores), default=None),
                      stationary_fraction=sum(v < .001 for v in changes)/len(changes) if changes else None,
                      hold_fraction=holds/len(pairs) if pairs else None,
                      tracking_mae_rad=sum(errors)/len(errors) if errors else None,
                      tracking_peak_rad=max(errors, default=None), recording_errors=self.errors)
        if self.invalid:
            result["instability"] = dict(invalid_joints=self.invalid, warning_counts=self.warning_counts,
                                         recent=self.motion[-8:],
                                         last_command=self.targets[-1] if self.targets else None)
        return result

    def sheet(self):
        from PIL import Image, ImageDraw
        if not self.last:
            return None
        self.thumbs[self.last["step"]] = jpeg(self.last["images"]["top"], (240, 180))
        steps = sorted(self.thumbs)
        chosen = sorted({steps[round(i*(len(steps)-1)/5)] for i in range(6)})
        out = Image.new("RGB", (720, 400))
        draw = ImageDraw.Draw(out)
        for i, step in enumerate(chosen):
            x, y = i%3*240, i//3*200
            out.paste(Image.open(BytesIO(base64.b64decode(self.thumbs[step]))), (x, y))
            draw.text((x+6, y+181), f"Step {step}", fill="white")
        buf = BytesIO()
        out.save(buf, "JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode()

    def publish(self, row, task, facts):
        if self.last and self.last["step"] not in self.frames:
            try:
                self.save_frame(self.last)
            except (OSError, KeyError, TypeError, ValueError) as error:
                self.errors.append(str(error))
        self.folder.mkdir(parents=True, exist_ok=True)
        info = self.summary()
        self.features["steps"] = row["steps"]
        if info["tracking_mae_rad"] is not None:
            self.features["tracking_mae_rad"] = info["tracking_mae_rad"]
        meta = dict(row, id=self.folder.name, geometry_id=geometry_id(task["garment"]),
                    frames=self.frames, features=self.features,
                    diagnostics=info, scene=facts)
        if "train_variant" in task:
            # Only the offline researcher sees the transformation. Source
            # and material filenames stay with the private reset recipe.
            recipe = task["train_variant"]
            meta["variation"] = {k: v for k, v in recipe.items() if k != "material"}
            meta["variation"]["material_swap"] = recipe["material"] is not None
        (self.folder / "motion.json").write_text(json.dumps(dict(samples=self.motion, commands=self.targets)))
        (self.folder / "start.json").write_text(json.dumps(task))
        tmp = self.folder / "meta.tmp"
        tmp.write_text(json.dumps(meta))
        tmp.replace(self.folder / "meta.json")
        return meta


class Archive:
    """Only completed Train records are addressable. Start recipes stay server-side."""
    def __init__(self, root, prior, pool, train_variation="off"):
        self.pool = pool
        self.train_variation = train_variation
        self.root = Path(root)
        self.entries = {}
        if prior:
            for path in sorted(Path(prior).glob("*/meta.json")):
                meta = json.loads(path.read_text())
                task = json.loads(path.with_name("start.json").read_text())
                cat, name = task["kind"], task["garment"]
                if name not in pool.get(cat, []) or path.parent.name != meta["id"]:
                    continue
                task["garment_index"] = pool[cat].index(name)
                meta["geometry_id"] = geometry_id(name)
                self.add(meta, task, path.parent)

    def add(self, meta, task, folder):
        self.entries[meta["id"]] = (meta, task, folder)

    def query(self, data):
        if "id" not in data:
            return {"episodes": [m for m, _, _ in self.entries.values()]}
        meta, _, folder = self.entries[data["id"]]
        file = data["file"]
        if file != "motion.json" and file not in {f"{i}.z" for i in meta["frames"]}:
            raise ValueError("unknown recording")
        return {"payload": base64.b64encode((folder / file).read_bytes()).decode()}

    def replay(self, key, tasks, demos):
        if key not in self.entries:
            raise ValueError("unknown Train recording")
        _, old, _ = self.entries[key]
        cat, idx = old["kind"], old["garment_index"]
        task = dict(kind=cat, garment=old["garment"], garment_index=idx, seed=old["seed"])
        if "demo" in old:
            number = old["demo"]
            available = demos[cat][idx] if cat in demos else []
            if not 0 <= number < len(available) or available[number]["pose"] != old["pose"]:
                raise ValueError("demonstration unavailable or changed")
            task.update(demo=number, pose=old["pose"])
        elif type(old["seed"]) is int and 100 <= old["seed"] < 900:
            task.update(reseed_garment_rng=True)
            if "train_variant" in old:
                from .train_variation import draw
                mode = old["train_variant"]["mode"]
                if self.train_variation not in (mode, "shape"):
                    raise ValueError("original Train variation mode unavailable for replay")
                recipe = draw(mode, cat, old["garment"], old["seed"], self.pool)
                if old["train_variant"] != recipe:
                    raise ValueError("Train variation recipe changed or unavailable")
                task["train_variant"] = recipe
        else:
            raise ValueError("outside the standard Train seed range")
        return next((i for i, item in enumerate(tasks) if item == task), len(tasks)), task
