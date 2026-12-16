"""Train-only adapter for the pinned LeHome garment loader.

Compose a private USD layer per rest shape *before* SingleClothPrim builds
its springs. Moving simulated particles after reset would stretch the
original garment and let it spring back. Never edit the source USD or JSON.
"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .garment_geometry import deform_garment
from .placement import placement_error
from .train_variation import validate_pool


def park_arms(env):
    """Move both simulated arms to LeHome's settling pose before a Train swap."""
    from scripts.utils.common import DUAL_ARM_HOME_POSITION

    for arm, pose in zip((env.left_arm, env.right_arm), DUAL_ARM_HOME_POSITION.reshape(2, 6)):
        target = arm.data.default_joint_pos.new_tensor(pose[None, :])
        zero = target * 0
        arm.set_joint_position_target(target)
        arm.set_joint_velocity_target(zero)
        arm.write_joint_state_to_sim(target, zero)
        # switch_garment advances sim.step() directly, bypassing the usual
        # env.step() flush. Don't let the last fold's targets drive those steps.
        arm.write_data_to_sim()


def write_rest_layer(source, destination, kind, cfg, factors):
    """Reference the original mesh, overriding only rest positions and bounds."""
    from pxr import Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateInMemory()
    # References inherit prim data but not the source stage's units or up axis.
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(root)
    root.GetReferences().AddReference(str(Path(source).resolve(strict=True)))
    mesh = UsdGeom.Mesh.Get(stage, "/World/mesh")
    if not mesh or not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
        raise ValueError("expected LeHome triangle mesh at /World/mesh")
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    points, distances = deform_garment(
        np.asarray(mesh.GetPointsAttr().Get()), list(cfg.check_point), kind, factors,
        list(cfg.success_distance), faces)
    points = np.ascontiguousarray(points, dtype=np.float32)
    bounds = np.array([points.min(axis=0), points.max(axis=0)])
    if not mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points)):
        raise ValueError("could not set Train mesh points")
    if not mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(bounds)):
        raise ValueError("could not set Train mesh bounds")
    if not stage.GetRootLayer().Export(str(destination)):
        raise OSError("could not write Train mesh layer")
    return distances


class TrainGarments:
    """Attach to one practice environment. The upstream switch reloads a config."""

    def __init__(self, env):
        self.env = env
        self.original = env.garment_loader.load_garment_config
        self.recipe = None
        self.layers = {}
        # The upstream loader resolves /Assets and other leading-slash
        # paths relative to the simulator checkout.
        self.folder = TemporaryDirectory(prefix=".train-cloth-", dir=Path.cwd())
        env.garment_loader.load_garment_config = self._load

    def _load(self, name, version="Release"):
        cfg = self.original(name, version)
        if self.recipe is None:
            return cfg
        if name != self.name or version != "Release":
            raise ValueError("unexpected garment for Train variant")
        factors = self.recipe["factors"]
        key = sha256(json.dumps([name, factors], sort_keys=True).encode()).hexdigest()
        out = Path(self.folder.name) / (key + ".usdc")
        if key not in self.layers:
            source = Path.cwd() / cfg.asset_path.lstrip("/")
            self.layers[key] = write_rest_layer(source, out, self.kind, cfg, factors)
        cfg.asset_path = "/" + str(out.relative_to(Path.cwd()))
        cfg.success_distance = self.layers[key]
        donor = self.recipe["material"]
        if donor:
            # Reuse the existing texture slots. The donor supplies only
            # appearance, never a different geometry or scoring config.
            palette = self.original(donor, version).visual_usd_paths
            slots = max(1, len(cfg.visual_usd_paths or []))
            cfg.visual_usd_paths = [palette[i % len(palette)] for i in range(slots)]
        self.expected = (cfg.asset_path, list(cfg.success_distance))
        return cfg

    def select(self, task):
        """Call before the upstream remote loop switches to the requested name."""
        recipe = task.get("train_variant")
        name, kind = task["garment_name"], task["garment_type"]
        if recipe:
            validate_pool({kind: [name, recipe["material"] or name]})
            if recipe["version"] != 1 or task.get("initial_pose") is not None:
                raise ValueError("invalid Train variation recipe")
        # LeHome simulates the new cloth before caching its initial points.
        # Waiting until env.reset() to clear the arms can deform that cache.
        same_name = self.env.cfg.garment_name == name
        changed = recipe != self.recipe
        if not same_name or changed:
            park_arms(self.env)
        self.name, self.kind, self.recipe = name, kind, recipe
        # The upstream loop owns name changes. We own same-name rebuilds,
        # including the switch back to an unmodified demonstration garment.
        if same_name and changed:
            self.env.switch_garment(name)

    def placement_error(self):
        """Inspect live world positions after settling, never the cached reset pose."""
        points = self.env.object.get_current_mesh_points()[0]
        return placement_error(points)

    def place(self):
        """Offset the freshly seeded pose before settling. Return a reset receipt."""
        if self.recipe is None:
            return None
        env, obj = self.env, self.env.object
        if (env.cfg.garment_name != self.name or
                (obj.garment_config.asset_path, list(obj.success_distance)) != self.expected):
            raise RuntimeError("LeHome did not load the requested garment and thresholds")
        pose = np.array(env.get_all_pose()["Garment"], dtype=float)
        pose[[0, 1, 2, 5]] += [self.recipe[k] for k in ("dx_m", "dy_m", "dz_m", "yaw_deg")]
        env.set_all_pose({"Garment": pose.tolist()})
        return self.recipe
