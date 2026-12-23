"""Experimental inter-panel contact for the pinned Newton NeDO CPU backend."""
import numpy as np
import warp as wp
from newton_neural._src.nedo.kernels import (
    TriMeshCollisionInfo, get_vertex_colliding_triangles_count,
    get_edge_colliding_edges_count, triangle_closest_point, nedo_contact_load,
    nedo_self_contact_force,
)

wp.set_module_options({"enable_backward": False})


def components(faces, areas):
    """Connected cloth panels. Smallest sheet supplies contact quadrature."""
    parent = np.arange(len(areas))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in faces:
        parent[root(a)] = parent[root(b)] = root(c)
    _, group = np.unique([root(i) for i in range(len(parent))], return_inverse=True)
    sizes = np.bincount(group, weights=areas)
    return group.astype(np.int32), sizes.astype(np.float32)


@wp.kernel
def panel_forces(
    pos: wp.array[wp.vec3], prev: wp.array[wp.vec3], tri: wp.array2d[int],
    edges: wp.array2d[int], info: TriMeshCollisionInfo,
    group: wp.array[int], sizes: wp.array[float], area: wp.array[float],
    band: float, mu: float, ke: float, eps: float, dt: float, parallel: float,
    history: wp.array2d[wp.vec3], update: int, forces: wp.array[wp.vec3],
):
    i = wp.tid()
    # Keep the original NeDO cubic edge and vertex contacts within a single
    # connected panel (zero contact damping in the station). Between panels
    # integrate each rest-area share exactly once per opposing sheet.
    if update == 0 and i < edges.shape[0]:
        a = edges[i, 2]
        b = edges[i, 3]
        start = info.edge_colliding_edges_offsets[i]
        for j in range(get_edge_colliding_edges_count(info, i)):
            other = info.edge_colliding_edges[2*(start+j)+1]
            if other < 0:
                continue
            c = edges[other, 2]
            d = edges[other, 3]
            if group[a] != group[c]:
                continue
            st = wp.closest_point_edge_edge(pos[a], pos[b], pos[c], pos[d], parallel)
            if st[2] > 0. and st[2] < band:
                x = wp.lerp(pos[a], pos[b], st[0])-wp.lerp(pos[c], pos[d], st[1])
                old = wp.lerp(prev[a], prev[b], st[0])-wp.lerp(prev[c], prev[d], st[1])
                load = nedo_contact_load(0, st[2], band, ke)
                f, rate = nedo_self_contact_force(load, x/st[2], x-old, 0., mu, eps, dt)
                wp.atomic_add(forces, a, (1.-st[0])*f)
                wp.atomic_add(forces, b, st[0]*f)
    if i >= group.shape[0]:
        return
    g = group[i]
    start_v = info.vertex_colliding_triangles_offsets[i]
    count = get_vertex_colliding_triangles_count(info, i)
    for h in range(sizes.shape[0]):
        if h == g and update == 1:
            continue
        if sizes[g] > sizes[h]*1.00001:
            continue
        best = float(band)
        face = int(-1)
        weights = wp.vec3(0.)
        normal = wp.vec3(0.)
        for k in range(count):
            t = info.vertex_colliding_triangles[2*(start_v+k)+1]
            if t < 0 or group[tri[t, 0]] != h:
                continue
            a0 = tri[t, 0]
            a1 = tri[t, 1]
            a2 = tri[t, 2]
            q, w, feature = triangle_closest_point(pos[a0], pos[a1], pos[a2], pos[i])
            dist = wp.length(pos[i]-q)
            if dist <= 0. or dist >= best:
                continue
            n = (pos[i]-q)/dist
            if h == g:
                old_q = w[0]*prev[a0]+w[1]*prev[a1]+w[2]*prev[a2]
                dx = (pos[i]-prev[i])-(q-old_q)
                magnitude = nedo_contact_load(0, dist, band, ke)
                force, speed = nedo_self_contact_force(magnitude, n, dx, 0., mu, eps, dt)
                wp.atomic_add(forces, i, force)
                for u in range(3):
                    wp.atomic_add(forces, tri[t, u], -w[u]*force)
            else:
                best = dist
                face = t
                weights = w
                normal = n
        if h == g:
            continue
        if face < 0:
            if update == 1:
                history[i, h] = wp.vec3(0.)
            continue
        relative = pos[i]-prev[i]
        for j in range(3):
            v = tri[face, j]
            relative -= weights[j]*(pos[v]-prev[v])
        shear = history[i, h]+relative
        shear -= normal*wp.dot(shear, normal)
        share = area[i]
        if sizes[h] <= sizes[g]*1.00001:
            share *= .5
        # 20 kPa at 1 mm compression. Coulomb return of an elastic shear
        # spring with stiffness equal to the normal tangent stiffness.
        p = band-best
        load_n = share*2.e10*p*p
        kt = 2.*share*2.e10*p
        if kt*wp.length(shear) > mu*load_n:
            shear = wp.normalize(shear)*(mu*load_n/kt)
        if update == 1:
            history[i, h] = shear
        else:
            reaction = load_n*normal-kt*shear
            wp.atomic_add(forces, i, reaction)
            for j in range(3):
                wp.atomic_add(forces, tri[face, j], -weights[j]*reaction)


class Intercloth:
    def __init__(self, model, area):
        group, sizes = components(model.tri_indices.numpy(), area)
        self.group = wp.array(group, dtype=int, device="cpu")
        self.sizes = wp.array(sizes, dtype=float, device="cpu")
        self.area = wp.array(area, dtype=float, device="cpu")
        self.history = wp.zeros((len(group), len(sizes)), dtype=wp.vec3, device="cpu")

    def evaluate(self, solver, state, dt, update=False):
        m = solver.model
        wp.launch(panel_forces, dim=max(len(self.group), m.edge_indices.shape[0]), device="cpu",
                  inputs=[state.particle_q, solver.particle_q_prev, m.tri_indices, m.edge_indices,
                          solver.trimesh_collision_info, self.group, self.sizes, self.area,
                          solver.particle_self_contact_margin, m.soft_contact_mu, m.soft_contact_ke,
                          solver.friction_epsilon, dt, solver._self_contact_edge_edge_parallel_epsilon,
                          self.history, int(update), solver.particle_forces])
