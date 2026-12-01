"""Signed distance field of the 3D structure: the 3D counterpart of the heightmap.

The terrain is split into what the feet walk on (the floor: a heightmap, ``heightmap.py``) and what the body must
not touch (walls, furniture, shelves, low ceilings: boxes). The structure is stored as one distance grid per tile
that has any, and queried trilinearly at world points, differentiable in the point. Collision rewards, terminations,
the world model's clearance input and the policy's 3D perception in imagination all read this field.
"""

from __future__ import annotations

import torch


class StructureSDF:
    def __init__(self, grids: torch.Tensor, tile_index: torch.Tensor, corner_xy: tuple[float, float], tile_size: float,
                 res: float, z0: float, clip: float):
        """grids: (T, nx, ny, nz) distances at voxel centres (any float dtype); tile_index: (rows, cols) index into
        grids, -1 where the tile has no structure; corner_xy: world xy of tile (0, 0)'s corner."""
        self.g = grids
        self.T, self.nx, self.ny, self.nz = grids.shape
        self.flat = grids.reshape(-1)
        self.tile_index = tile_index
        self.rows, self.cols = tile_index.shape
        self.cx, self.cy = corner_xy
        self.size, self.res, self.z0, self.clip = tile_size, res, z0, clip
        self.empty = self.T == 0

    @classmethod
    def none(cls, device: str) -> "StructureSDF":
        return cls(torch.zeros(0, 2, 2, 2, device=device), torch.full((1, 1), -1, dtype=torch.long, device=device),
                   (0.0, 0.0), 8.0, 0.05, 0.0, 0.6)

    def _tile(self, x: torch.Tensor):
        u, v = (x[..., 0] - self.cx) / self.size, (x[..., 1] - self.cy) / self.size
        r, c = u.floor().long(), v.floor().long()
        inside = (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)
        t = self.tile_index[r.clamp(0, self.rows - 1), c.clamp(0, self.cols - 1)]
        t = torch.where(inside, t, torch.full_like(t, -1))
        # tile-local coordinates in voxels (voxel centres at integer + 0.5)
        lx = (u - r) * self.size / self.res - 0.5
        ly = (v - c) * self.size / self.res - 0.5
        lz = (x[..., 2] - self.z0) / self.res - 0.5
        return t, lx, ly, lz

    def query(self, x: torch.Tensor) -> torch.Tensor:
        """Distance to the structure at world points x (..., 3), in [-clip, clip]; differentiable w.r.t. x.

        Tiles without structure and points outside the terrain return ``clip`` (a 0.5 m seam band of every tile is
        structure-free, so a tile's field is ``clip``-far at its edge and neighbours need not be blended).
        """
        if self.empty:
            return torch.full(x.shape[:-1], self.clip, device=x.device, dtype=x.dtype) + 0.0 * x[..., 0]
        t, lx, ly, lz = self._tile(x)
        lx, ly = lx.clamp(0, self.nx - 1.001), ly.clamp(0, self.ny - 1.001)
        lz = lz.clamp(0, self.nz - 1.001)
        i0, j0, k0 = lx.floor().long(), ly.floor().long(), lz.floor().long()
        fx, fy, fz = lx - i0, ly - j0, lz - k0
        base = ((t.clamp(min=0) * self.nx + i0) * self.ny + j0) * self.nz + k0
        sx, sy = self.ny * self.nz, self.nz

        def at(off):
            return self.flat[base + off].to(x.dtype)

        c00 = at(0) * (1 - fz) + at(1) * fz
        c01 = at(sy) * (1 - fz) + at(sy + 1) * fz
        c10 = at(sx) * (1 - fz) + at(sx + 1) * fz
        c11 = at(sx + sy) * (1 - fz) + at(sx + sy + 1) * fz
        d = (c00 * (1 - fy) + c01 * fy) * (1 - fx) + (c10 * (1 - fy) + c11 * fy) * fx
        return torch.where(t >= 0, d, torch.full_like(d, self.clip))

    def query_nearest(self, x: torch.Tensor) -> torch.Tensor:
        """Nearest-voxel distance (no gradient): for perception grids."""
        if self.empty:
            return torch.full(x.shape[:-1], self.clip, device=x.device, dtype=x.dtype)
        t, lx, ly, lz = self._tile(x)
        i = lx.round().long().clamp(0, self.nx - 1)
        j = ly.round().long().clamp(0, self.ny - 1)
        k = lz.round().long().clamp(0, self.nz - 1)
        d = self.flat[((t.clamp(min=0) * self.nx + i) * self.ny + j) * self.nz + k].to(x.dtype)
        return torch.where(t >= 0, d, torch.full_like(d, self.clip))
