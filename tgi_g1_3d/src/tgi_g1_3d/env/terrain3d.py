"""3D terrain for the base env: the overhang tiles (``overhangs.py``) as extra columns of the training terrain.

The generator builds the base env's 2.5D sub-terrains as usual and the overhang tiles itself. It keeps what the
simulator, the heightmap and the distance field each need:

    terrain_mesh    floor + overhangs: what physics collides with and the LiDAR sees
    floor_mesh      floor only: what the heightmap is ray-cast from, so a ceiling never reads as ground
    tiles3d         per (row, col): the overhang tile (its boxes: the distance grid)
"""

from __future__ import annotations

import zlib

import numpy as np

LAST: dict = {}  # the generator of the last terrain built in this process


def struct_tile_cfg(family: str, proportion: float):
    from isaaclab.terrains.sub_terrain_cfg import SubTerrainBaseCfg
    from isaaclab.utils.configclass import configclass

    def _built_by_generator(difficulty: float, cfg):
        raise RuntimeError("overhang tiles are built by Terrain3DGenerator")

    @configclass
    class OverhangTileCfg(SubTerrainBaseCfg):
        function = _built_by_generator
        family: str = "lowbar"

    return OverhangTileCfg(family=family, proportion=proportion)


def generator_cls():
    import trimesh
    from isaaclab.terrains import TerrainGenerator
    from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh

    from . import overhangs

    class Terrain3DGenerator(TerrainGenerator):
        def __init__(self, cfg, device: str = "cpu"):
            self.tiles3d: dict[tuple[int, int], overhangs.OverhangTile] = {}
            self._structure_parts = []
            super().__init__(cfg, device)
            # the base class centred the mesh; shift the structure the same way
            shift = np.eye(4)
            shift[:2, -1] = -cfg.size[0] * cfg.num_rows * 0.5, -cfg.size[1] * cfg.num_cols * 0.5
            self.floor_mesh = self.terrain_mesh
            self.structure_mesh = None
            if self._structure_parts:
                self.structure_mesh = trimesh.util.concatenate(self._structure_parts)
                self.structure_mesh.apply_transform(shift)
                self.terrain_mesh = trimesh.util.concatenate([self.floor_mesh, self.structure_mesh])
            self.corner_xy = (float(shift[0, -1]), float(shift[1, -1]))
            n_s = 0 if self.structure_mesh is None else len(self.structure_mesh.faces)
            print(f"[terrain3d] {len(self.tiles3d)} 3D tiles ({sum(t.has_structure for t in self.tiles3d.values())} "
                  f"with structure), floor {len(self.floor_mesh.faces)} + structure {n_s} triangles", flush=True)
            LAST["gen"] = self

        def _generate_random_terrains(self):
            self._generate_curriculum_terrains()

        def _generate_curriculum_terrains(self):
            proportions = np.array([sub.proportion for sub in self.cfg.sub_terrains.values()], dtype=float)
            proportions /= proportions.sum()
            cols = [int(np.min(np.where(c / self.cfg.num_cols + 0.001 < np.cumsum(proportions))[0]))
                    for c in range(self.cfg.num_cols)]
            subs = list(self.cfg.sub_terrains.values())
            base_seed = self.cfg.seed if self.cfg.seed is not None else int(self.np_rng.integers(1 << 30))
            size = np.array(self.cfg.size)
            lower, upper = self.cfg.difficulty_range
            for col in range(self.cfg.num_cols):
                sub = subs[cols[col]]
                for row in range(self.cfg.num_rows):
                    d = lower + (upper - lower) * (row + self.np_rng.uniform()) / self.cfg.num_rows
                    if not hasattr(sub, "family"):
                        mesh, origin = self._get_terrain_mesh(d, sub)
                        self._add_sub_terrain(mesh, origin, row, col, sub)
                        continue
                    built = overhangs.build(sub.family, d, zlib.crc32(f"{base_seed}:{row}:{col}".encode()))
                    self.tiles3d[(row, col)] = built
                    slope = self.cfg.slope_threshold if self.cfg.slope_threshold is not None else 0.75
                    floor = overhangs.floor_mesh(convert_height_field_to_mesh, self.cfg.vertical_scale, slope)
                    centre = np.eye(4)
                    centre[:2, -1] = -size * 0.5
                    floor.apply_transform(centre)
                    origin = built.origin.copy()
                    origin[:2] -= size * 0.5
                    self._add_sub_terrain(floor, origin, row, col, sub)
                    s = overhangs.structure_mesh(built)
                    if s is not None:
                        place = np.eye(4)
                        place[:2, -1] = row * size[0], col * size[1]
                        s.apply_transform(place)
                        self._structure_parts.append(s)

    return Terrain3DGenerator


def sdf_grids(gen):
    """Distance grids of the tiles with structure: (grids (T, n, n, nz) float16 numpy, tile_index (rows, cols))."""
    from . import overhangs

    index = -np.ones((gen.cfg.num_rows, gen.cfg.num_cols), dtype=np.int64)
    grids = []
    for (row, col), t in sorted(gen.tiles3d.items()):
        if t.structure:
            index[row, col] = len(grids)
            grids.append(overhangs.structure_sdf(t.structure))
    n = int(round(overhangs.TILE / overhangs.SDF_RES))
    g = np.stack(grids) if grids else np.zeros((0, n, n, overhangs.SDF_NZ), np.float16)
    return g, index
