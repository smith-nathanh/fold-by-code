"""Private, deterministic recipes for fresh Train starts. No simulator imports."""
from hashlib import sha256
import json
import random


MODES = ("off", "pose", "shape")
KINDS = ("top_short", "top_long", "pant_short", "pant_long")


def geometry_id(name):
    """Opaque base mesh + scale group, verified by scripts/check-train-variants.py."""
    for category in ("Top_Short", "Pant_Short"):
        if name in (f"{category}_Seen_1", f"{category}_Seen_2"):
            name = f"{category}_Seen_0"
        elif name == f"{category}_Seen_4":
            name = f"{category}_Seen_3"
    return sha256(("geometry/" + name).encode()).hexdigest()


def validate_pool(pool):
    """Allow subsets of the original Train split only, even with a custom manifest."""
    if not isinstance(pool, dict) or not pool or not any(pool.values()):
        raise ValueError("variation requires a nonempty Train garment pool")
    for kind, names in pool.items():
        allowed = [f"{kind.title()}_Seen_{i}" for i in range(5)] if kind in KINDS else []
        if not allowed or not isinstance(names, list) or any(name not in allowed for name in names):
            raise ValueError("variation is restricted to the original Train garments (Seen_0..4)")


def draw(mode, kind, garment, seed, pool):
    """Separate RNG from LeHome. Pose and appearance match across both modes."""
    validate_pool(pool)
    if mode not in ("pose", "shape") or garment not in pool.get(kind, ()):
        raise ValueError("invalid Train variation or source garment")
    rng = random.Random(f"foldkit-v1/{garment}/{seed}")

    def jitter(amount):
        return round(rng.uniform(-amount, amount), 6)

    factors = {"size": 1 + jitter(.05)}
    # Swap materials only within the active practice pool. One Train asset
    # has no external materials, so cannot serve as a palette.
    donors = sorted(n for n in pool[kind] if n not in (garment, "Top_Long_Seen_0"))
    # Allow extra clearance for wider, tilted garments before they settle.
    recipe = dict(version=1, mode=mode, factors=factors, dx_m=jitter(.01),
                  dy_m=jitter(.01), dz_m=.015, yaw_deg=jitter(5),
                  material=rng.choice(donors) if donors and rng.random() < .5 else None)
    if mode == "shape":
        from .garment_geometry import factor_names
        for name in factor_names(kind):
            if name != "size":
                factors[name] = 1 + jitter(.05)
    return recipe


def placement_digest(garment, layout, variant=None):
    # Keep the pre-variation hash for unmodified starts and historical logs.
    parts = [garment, layout]
    if variant:
        parts.append(variant)
    key = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return sha256(key.encode()).hexdigest()
