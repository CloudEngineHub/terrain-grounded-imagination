"""Overhang tiles: flat 8 m tiles with low bars, a low ceiling or wide ledges that the robot has to duck under.

Each tile is a flat floor plus "ducks", axis-aligned boxes whose bottom is below the standing robot's head. The floor is
the ground (a heightfield mesh, ray-cast into the heightmap); the ducks are overhang: physical in the simulator and
seen by the LiDAR, and stored as a signed distance grid per tile (the coarse layer of ``mdp/field.py``).

The clearance under an overhang is ``duck_height(d)``, 1.50 m at difficulty 0 (above the standing G1, 1.31 m) down
to 1.00 m at difficulty 1. A 0.5 m band along every tile edge is free of structure, so tiles join without overlap.

The tile layout (8 m tiles on a 5 cm grid, structure-free seam band) comes from the tile code of the HALO task.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TILE = 8.0
RES = 0.05  # floor grid
N = int(TILE / RES)
SEAM = 0.5
LO, HI = SEAM, TILE - SEAM  # structure-free seam band
FLOOR_MESH_RES = 0.1

# signed distance grid of a tile
SDF_RES = 0.05
SDF_Z0, SDF_NZ = -0.4, 56  # z in [-0.4, 2.4)
SDF_CLIP = 0.6

Box = tuple[float, float, float, float, float, float]  # x0, x1, y0, y1, z0, z1 (tile-local, absolute z)


def lerp(a, b, d):
    return a + (b - a) * float(np.clip(d, 0.0, 1.0))


def duck_height(d: float) -> float:
    """Clearance under an overhang. It starts above the standing robot (1.31 m), so that the first levels teach
    "walking under things is fine" and each further level asks for a few centimetres more."""
    return lerp(1.50, 1.00, d)


class _Ducks(list):
    def add(self, x0, x1, y0, y1, z0, z1):
        if x1 > x0 and y1 > y0 and z1 > z0:
            self.append((float(x0), float(x1), float(y0), float(y1), float(z0), float(z1)))


def lowbar(d: float, seed: int = 0) -> list[Box]:
    """Flat floor with low bars to duck under.

    Two bars along x and two along y cross the whole tile at 1.5 - 2.6 m from the centre, so every way out of the
    spawn square passes under one, plus, on every second tile, a few short bars further out. Clearance 1.50 -> 1.00 m
    (the standing G1 is 1.31 m), bar depth 0.1 -> 0.5 m.
    """
    rng = np.random.default_rng(seed)
    t = _Ducks()
    mid = TILE / 2

    def z():
        return duck_height(d) + rng.uniform(-0.02, 0.02)

    for axis in (0, 1):
        for sign in (-1, 1):
            u = mid + sign * rng.uniform(1.5, 2.6)
            w = rng.uniform(0.1, lerp(0.15, 0.5, d))
            zz = z()
            box = (u - w / 2, u + w / 2, LO, HI) if axis == 0 else (LO, HI, u - w / 2, u + w / 2)
            t.add(*box, zz, zz + 0.2)
    # every second tile (by seed) has no bars beyond the ring: 1-2 m of open floor after ducking, so that standing
    # back up in the open is part of the training data (with the outer bars a robot is almost always near one)
    for _ in range(0 if seed % 2 else int(round(lerp(2, 6, d)))):  # short bars in the outer ring
        axis, sign = int(rng.integers(2)), rng.choice([-1, 1])
        u = mid + sign * rng.uniform(2.9, 3.3)
        a0 = rng.uniform(LO, HI - 1.5)
        w, zz = rng.uniform(0.1, 0.3), z()
        box = (u - w / 2, u + w / 2, a0, a0 + 1.5) if axis == 0 else (a0, a0 + 1.5, u - w / 2, u + w / 2)
        t.add(*box, zz, zz + 0.2)
    return list(t)


def lowceil(d: float, seed: int = 0) -> list[Box]:
    """Flat floor under a ceiling that gets lower away from the spawn point: ducking without a way around it.

    Square rings around the tile centre: 1.50 m clear above the spawn square (half-width 0.6 m), then one step lower
    every 0.2 m down to the level's duck clearance (1.50 -> 1.00 m over difficulty) from 2.4 m out to the seam band.
    Each step is at most 6 cm, so every metre walked asks for a slightly lower posture, and below a ceiling the
    distance field's gradient is vertical. The goal is always under the ceiling.
    """
    rng = np.random.default_rng(seed)
    t = _Ducks()
    mid = TILE / 2
    low = duck_height(d) + rng.uniform(-0.02, 0.02)
    radii = [0.0] + [0.6 + 0.2 * i for i in range(10)] + [HI - mid]  # ring edges (half-widths)
    n = len(radii) - 1
    for i in range(n):
        z = lerp(1.50, low, min(i / (n - 1), 1.0))
        r0, r1 = radii[i], radii[i + 1]
        if r0 == 0.0:
            t.add(mid - r1, mid + r1, mid - r1, mid + r1, z, z + 0.15)
            continue
        t.add(mid - r1, mid + r1, mid + r0, mid + r1, z, z + 0.15)  # +y strip
        t.add(mid - r1, mid + r1, mid - r1, mid - r0, z, z + 0.15)  # -y strip
        t.add(mid + r0, mid + r1, mid - r0, mid + r0, z, z + 0.15)  # +x strip
        t.add(mid - r1, mid - r0, mid - r0, mid + r0, z, z + 0.15)  # -x strip
    return list(t)


def ledge(d: float, seed: int = 0) -> list[Box]:
    """Flat floor with wide ledges to walk under: an abrupt low overhang, 0.8 - 2.2 m deep.

    One slab per side crosses the whole tile and starts 1.3 - 2.0 m from the centre, so every way out of the spawn
    square goes under one for a metre or two (a bar is passed in one step; a ledge has to be walked under ducked).
    Clearance 1.50 -> 1.00 m, as for the bars. Slabs that end before the seam band leave open floor behind them:
    the place to stand back up.
    """
    rng = np.random.default_rng(seed)
    t = _Ducks()
    mid = TILE / 2
    for axis in (0, 1):
        for sign in (-1, 1):
            a0 = rng.uniform(1.3, 2.0)
            a1 = min(a0 + rng.uniform(0.8, 2.2), HI - mid)
            z = duck_height(d) + rng.uniform(-0.02, 0.02)
            u0, u1 = sorted((mid + sign * a0, mid + sign * a1))
            box = (u0, u1, LO, HI) if axis == 0 else (LO, HI, u0, u1)
            t.add(*box, z, z + 0.3)
    return list(t)


FAMILIES = {"lowbar": lowbar, "lowceil": lowceil, "ledge": ledge}


@dataclass
class OverhangTile:
    family: str
    d: float
    origin: np.ndarray  # (3,) tile-local spawn point
    structure: list  # the overhang boxes: the coarse distance grid

    @property
    def has_structure(self) -> bool:
        return len(self.structure) > 0


def build(family: str, d: float, seed: int) -> OverhangTile:
    ducks = FAMILIES[family](d, seed)
    return OverhangTile(family, d, np.array([TILE / 2, TILE / 2, 0.0]), ducks)


def _box_mesh(boxes):
    import trimesh

    return [trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0),
                                 transform=trimesh.transformations.translation_matrix(
                                     (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1))))
            for x0, x1, y0, y1, z0, z1 in boxes]


def floor_mesh(hf_to_mesh, vertical_scale: float = 0.005, slope_threshold: float = 0.75):
    """What the feet walk on: the flat floor of a tile as a heightfield mesh (FLOOR_MESH_RES)."""
    import trimesh

    n_v = int(round(TILE / FLOOR_MESH_RES)) + 1
    hf = np.zeros((n_v, n_v), dtype=np.int16)
    vertices, triangles = hf_to_mesh(hf, FLOOR_MESH_RES, vertical_scale, slope_threshold)
    return trimesh.util.concatenate([trimesh.Trimesh(vertices=vertices, faces=triangles, process=False)])


def structure_mesh(tile: OverhangTile):
    import trimesh

    return trimesh.util.concatenate(_box_mesh(tile.structure)) if tile.structure else None


def structure_sdf(boxes: list) -> np.ndarray:
    """Signed distance (m) to the union of the boxes on the tile's voxel-centre grid, clipped to +-SDF_CLIP.

    (TILE / SDF_RES, TILE / SDF_RES, SDF_NZ) float16. Exact outside the boxes (the minimum over the boxes' exact
    distances); each box only updates its SDF_CLIP neighbourhood.
    """
    n = int(round(TILE / SDF_RES))
    out = np.full((n, n, SDF_NZ), SDF_CLIP, dtype=np.float32)
    cx = (np.arange(n) + 0.5) * SDF_RES
    cz = SDF_Z0 + (np.arange(SDF_NZ) + 0.5) * SDF_RES
    for x0, x1, y0, y1, z0, z1 in boxes:
        i0, i1 = max(0, int((x0 - SDF_CLIP) / SDF_RES)), min(n, int(np.ceil((x1 + SDF_CLIP) / SDF_RES)))
        j0, j1 = max(0, int((y0 - SDF_CLIP) / SDF_RES)), min(n, int(np.ceil((y1 + SDF_CLIP) / SDF_RES)))
        k0 = max(0, int((z0 - SDF_CLIP - SDF_Z0) / SDF_RES))
        k1 = min(SDF_NZ, int(np.ceil((z1 + SDF_CLIP - SDF_Z0) / SDF_RES)))
        if i0 >= i1 or j0 >= j1 or k0 >= k1:
            continue
        qx = np.abs(cx[i0:i1] - 0.5 * (x0 + x1)) - 0.5 * (x1 - x0)
        qy = np.abs(cx[j0:j1] - 0.5 * (y0 + y1)) - 0.5 * (y1 - y0)
        qz = np.abs(cz[k0:k1] - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0)
        QX, QY, QZ = qx[:, None, None], qy[None, :, None], qz[None, None, :]
        outside = np.sqrt(np.maximum(QX, 0) ** 2 + np.maximum(QY, 0) ** 2 + np.maximum(QZ, 0) ** 2)
        inside = np.minimum(np.maximum(np.maximum(QX, QY), QZ), 0.0)
        sub = out[i0:i1, j0:j1, k0:k1]
        np.minimum(sub, outside + inside, out=sub)
    return np.clip(out, -SDF_CLIP, SDF_CLIP).astype(np.float16)
