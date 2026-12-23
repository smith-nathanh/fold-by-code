"""Full-size T-shirt with welded seams and a fabric described in physical units.

Standalone alternative to scene.shirt(). Existing benchmarks do not use it.
Fabric values are literature-scale defaults, not measurements of a real shirt.
"""
from dataclasses import dataclass

import numpy as np

# Flat adult medium, metres. Right half of the outline from hem centre to collar.
HEM, CHEST, LENGTH = .26, .26, .72
ARMPIT, CUFF_LOW, CUFF_HIGH, NECK = (CHEST, .50), (.41, .43), (.46, .60), .09
DEPTH = {"front": .09, "back": .02}


@dataclass(frozen=True)
class Fabric:
    density: float = .150    # kg/m2
    bending: float = 1.5e-6  # N m, plate rigidity averaged over direction
    shear: float = 80.       # N/m, Newton tri_ke
    area: float = 100.       # N/m, Newton tri_ka
    spacing: float = .002    # m, layer separation used by contact


@dataclass(frozen=True)
class Garment:
    points: np.ndarray  # initial flat garment, panels held slightly apart
    rest: np.ndarray    # flat pattern coordinates, z = 0
    faces: np.ndarray
    seams: np.ndarray   # vertex pairs shared by front and back


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def _line(a, b, h):
    a, b = np.array(a, float), np.array(b, float)
    n = max(1, round(np.linalg.norm(b-a)/h))
    return a + (b-a)*np.arange(n)[:, None]/n


def _outline(h, depth):
    """Counterclockwise boundary and a flag for each edge that is sewn."""
    right = [((HEM, 0.), ARMPIT, True), (ARMPIT, CUFF_LOW, True),
             (CUFF_LOW, CUFF_HIGH, False), (CUFF_HIGH, (NECK, LENGTH), True)]
    pieces = [(_line(a, b, h), sewn) for a, b, sewn in right]
    n = max(6, round(np.pi*np.hypot(NECK, depth)/np.sqrt(2)/h))
    u = np.pi*np.arange(n)/n
    pieces.append((np.c_[NECK*np.cos(u), LENGTH-depth*np.sin(u)], False))
    # Mirroring the sampled right side keeps both panels' seam points identical.
    for a, b, sewn in reversed(right):
        pieces.append((_line(b, a, h)*[-1, 1], sewn))
    pieces.append((_line((-HEM, 0.), (HEM, 0.), h), False))
    return (np.vstack([p for p, _ in pieces]),
            np.concatenate([np.full(len(p), s) for p, s in pieces]))


def _inside(p, poly):
    a, b = poly, np.roll(poly, -1, axis=0)
    x, y = p[:, None, 0], p[:, None, 1]
    spans = (a[:, 1] > y) != (b[:, 1] > y)
    dy = np.where(b[:, 1] == a[:, 1], 1., b[:, 1]-a[:, 1])
    return (spans & (x < a[:, 0]+(y-a[:, 1])*(b[:, 0]-a[:, 0])/dy)).sum(1) % 2 == 1


def _distance(p, poly):
    a, d = poly, np.roll(poly, -1, axis=0)-poly
    u = np.clip(((p[:, None]-a)*d).sum(-1)/(d*d).sum(-1), 0, 1)
    return np.linalg.norm(p[:, None]-a-u[..., None]*d, axis=-1).min(1)


def _delaunay(p):
    """Bowyer-Watson. Adequate for the few thousand points of one panel."""
    n, c, r = len(p), p.mean(0), 50*np.ptp(p)
    q = np.vstack([p, c+[-r, -r], c+[r, -r], c+[0, r]])
    tri = np.array([[n, n+1, n+2]])

    def circle(t):
        a, b, c = q[t[:, 0]], q[t[:, 1]]-q[t[:, 0]], q[t[:, 2]]-q[t[:, 0]]
        d = 2*(b[:, 0]*c[:, 1]-b[:, 1]*c[:, 0])
        bb, cc = (b*b).sum(1), (c*c).sum(1)
        o = np.c_[c[:, 1]*bb-b[:, 1]*cc, b[:, 0]*cc-c[:, 0]*bb]/d[:, None]
        return a+o, (o*o).sum(1)

    centre, radius = circle(tri)
    for i in range(n):
        bad = ((centre-q[i])**2).sum(1) < radius*(1-1e-12)
        t = tri[bad]
        e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        key = e.min(1)*len(q)+e.max(1)
        _, first, count = np.unique(key, return_index=True, return_counts=True)
        rim = e[first[count == 1]]
        new = np.c_[rim, np.full(len(rim), i)]
        nc, nr = circle(new)
        tri = np.vstack([tri[~bad], new])
        centre, radius = np.vstack([centre[~bad], nc]), np.r_[radius[~bad], nr]
    return tri[(tri < n).all(1)]


def _panel(h, depth, rng):
    edge, sewn = _outline(h, depth)
    x = np.arange(-.5, .5, h)
    y = np.arange(0., LENGTH, h*np.sqrt(3)/2)
    grid = np.stack(np.meshgrid(x, y), -1)
    grid[1::2, :, 0] += h/2
    grid = grid.reshape(-1, 2) + rng.uniform(-.12*h, .12*h, (grid.size//2, 2))
    grid = grid[_inside(grid, edge)]
    grid = grid[_distance(grid, edge) > .6*h]
    p = np.vstack([edge, grid])
    # A tiny offset avoids exactly collinear or cocircular boundary samples.
    t = _delaunay(p+rng.uniform(-1e-5*h, 1e-5*h, p.shape))
    t = t[_inside(p[t].mean(1), edge)]
    area = _cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]])/2
    t = t[area > 1e-4*h*h]
    n = len(edge)
    present = {tuple(sorted(e)) for f in t for e in zip(f, np.roll(f, -1))}
    if any(tuple(sorted((i, (i+1) % n))) not in present for i in range(n)):
        raise ValueError(f"panel boundary was not recovered at {h:g} m")
    return p, t, sewn


def tee(h=.02, *, scale=1., gap=.003, seed=0):
    """Two panels sharing vertices along the sides, sleeves and shoulders."""
    rng = np.random.default_rng(seed)
    front, tf, sewn = _panel(h/scale, DEPTH["front"], rng)
    back, tb, sewn_back = _panel(h/scale, DEPTH["back"], rng)

    def seam_list(p, flags):
        n = len(flags)
        pairs = [(i, (i+1) % n) for i in np.flatnonzero(flags)]
        return pairs, sorted({i for e in pairs for i in e})

    pairs, vf = seam_list(front, sewn)
    _, vb = seam_list(back, sewn_back)
    if len(vf) != len(vb) or not np.allclose(front[vf], back[vb]):
        raise ValueError("front and back seams differ")
    index = np.full(len(back), -1)
    index[vb] = vf
    free = index < 0
    index[free] = len(front)+np.arange(free.sum())
    flat = np.vstack([front, back[free]])*scale
    faces = np.vstack([tf, index[tb][:, ::-1]])
    # Each panel bulges away from the seam only as far as the layer gap.
    z = np.r_[np.full(len(front), gap/2), np.full(free.sum(), -gap/2)]
    z[vf] = 0.
    rest = np.c_[flat, np.zeros(len(flat))]
    points = np.c_[flat, z]
    return Garment(points.astype(np.float32), rest.astype(np.float32),
                   faces.astype(np.int32), np.array(pairs))


def hinges(faces):
    """Interior edges with the two faces that meet there."""
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(len(faces)), 3)
    e = np.sort(e, 1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = np.flatnonzero((e[1:] == e[:-1]).all(1))
    return e[same], np.c_[owner[same], owner[same+1]]


def rigidity(rest, faces, angles=(0, 30, 60, 90, 120, 150)):
    """Plate rigidity of unit edge_ke when a flat panel is rolled on a cylinder.

    Newton stores edge_ke * edge_length * angle**2 / 2 per hinge, so the same
    edge_ke is a different fabric on every mesh. This measures the conversion.
    """
    p = np.asarray(rest, float)[:, :2]
    e, f = hinges(faces)
    length = np.linalg.norm(p[e[:, 0]]-p[e[:, 1]], axis=1)
    tri = p[faces]
    area = abs(_cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])).sum()/2
    k, out = 1., []
    for a in np.radians(angles):
        u = p@[np.cos(a), np.sin(a)]
        w = p@[-np.sin(a), np.cos(a)]
        x = np.c_[np.sin(k*u)/k, w, (1-np.cos(k*u))/k][faces]
        n = np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        angle = np.arcsin(np.clip(np.linalg.norm(np.cross(n[f[:, 0]], n[f[:, 1]]), axis=1), 0, 1))
        out.append((length*angle**2).sum()/(area*k*k))
    return np.array(out)


def _panels_only(garment):
    """Faces of the front panel, used for the flat bending conversion."""
    up = np.cross(garment.rest[garment.faces[:, 1]]-garment.rest[garment.faces[:, 0]],
                  garment.rest[garment.faces[:, 2]]-garment.rest[garment.faces[:, 0]])[:, 2] > 0
    return garment.faces[up]


def edge_stiffness(rest, faces, bending):
    return bending/rigidity(rest, faces).mean()


def add(builder, garment, fabric=Fabric()):
    """Add one garment to a Newton builder. Place it by setting particle_q later.

    Every hinge rests flat. Seam hinges carry no bending stiffness: two sewn
    panels lie flat or open freely, and contact keeps the layers apart.
    """
    import warp as wp
    e0, p0 = builder.edge_count, builder.particle_count
    builder.add_cloth_mesh(
        pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
        vertices=garment.points, indices=garment.faces.ravel().tolist(),
        density=fabric.density, tri_ke=fabric.shear, tri_ka=fabric.area, tri_kd=.0002,
        edge_ke=edge_stiffness(garment.rest, _panels_only(garment), fabric.bending),
        edge_kd=.00001, particle_radius=fabric.spacing)
    sewn = {tuple(sorted(map(int, e))) for e in garment.seams}
    count = 0
    for i in range(e0, builder.edge_count):
        builder.edge_rest_angle[i] = 0.
        # Newton's columns 2 and 3 are the shared edge.
        pair = tuple(sorted(int(v)-p0 for v in builder.edge_indices[i][2:4]))
        if pair in sewn:
            builder.edge_bending_properties[i] = (0., 0.)
            count += 1
    if count != len(sewn):
        raise ValueError("not every seam hinge was found")
    return np.arange(p0, builder.particle_count)
