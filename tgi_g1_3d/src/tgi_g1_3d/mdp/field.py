"""One 3D distance field of all geometry: what every body part, the soles included, asks the same question of.

Storage is two layers, queried together at arbitrary 3D points (distance and surface normal):

    columns   everything that stands on the ground, at fine resolution: the floor, stepping stones, small obstacles,
              walls, rock. A grid of column tops (ray-cast from above); each cell is an exact box from its top down,
              so stone edges and the flanks of a 10 cm block are sharp at the grid resolution.
    coarse    everything that overhangs (shelf boards, table tops, beams, low ceilings, wall bulges): the signed
              distance grid of ``sdf.py`` at 5 cm. Flat faces are exact under trilinear interpolation.

Nothing downstream uses "the height at xy": a sole point is supported where it is close to a surface whose normal
points up, whatever layer that surface is in (so a table top or a box is a foothold), and any body part can ask how
far it is from the ground as well as from a wall.

The query is differentiable in the point. The nearest column is selected without gradient over a small window, then
the distance to that one column is recomputed with gradient, so the graph holds one cell per point, not the window.
"""

from __future__ import annotations

import torch

from .sdf import StructureSDF


class GeometryField:
    def __init__(self, tops: torch.Tensor, origin_xy: tuple[float, float], res: float,
                 coarse: StructureSDF | None = None, window: int = 3, clip: float = 0.6):
        """tops: (NX, NY) column top heights at nodes origin + (i, j) * res; window: cells searched each way."""
        self.h = tops
        self.nx, self.ny = tops.shape
        self.ox, self.oy = origin_xy
        self.res, self.clip = res, clip
        self.coarse = coarse if coarse is not None and not coarse.empty else None
        k = torch.arange(-window, window + 1, device=tops.device)
        di, dj = torch.meshgrid(k, k, indexing="ij")
        self.di, self.dj = di.flatten(), dj.flatten()

    def _column(self, x, i, j):
        """Signed distance and unit normal from points x (..., 3) to the columns (i, j) (same leading shape)."""
        half = 0.5 * self.res
        ex = x[..., 0] - (self.ox + i * self.res)
        ey = x[..., 1] - (self.oy + j * self.res)
        dx, dy = torch.relu(ex.abs() - half), torch.relu(ey.abs() - half)
        dz = x[..., 2] - self.h[i.clamp(0, self.nx - 1), j.clamp(0, self.ny - 1)]
        lat2 = dx * dx + dy * dy
        above = dz > 0
        beside = ~above & (lat2 > 0)
        d_out = torch.sqrt(lat2 + torch.relu(dz) ** 2 + 1e-12)
        d = torch.where(above, d_out, torch.where(beside, torch.sqrt(lat2 + 1e-12), dz))
        return d, (ex, ey, dx, dy, dz, above, beside)

    def query(self, x: torch.Tensor, normal: bool = False):
        """Signed distance (..., ) to the nearest surface, clipped to ``clip``; with ``normal`` also its unit
        normal (..., 3) (no gradient through the normal). Differentiable w.r.t. x."""
        xd = x.detach()
        i0 = ((xd[..., 0] - self.ox) / self.res).round().long()
        j0 = ((xd[..., 1] - self.oy) / self.res).round().long()
        with torch.no_grad():  # which column is nearest
            I, J = i0.unsqueeze(-1) + self.di, j0.unsqueeze(-1) + self.dj
            d_all, _ = self._column(xd.unsqueeze(-2), I, J)
            best = d_all.argmin(-1, keepdim=True)
            i, j = I.gather(-1, best).squeeze(-1), J.gather(-1, best).squeeze(-1)
        d, (ex, ey, dx, dy, dz, above, beside) = self._column(x, i, j)
        n = None
        if normal:
            with torch.no_grad():
                sx, sy = torch.sign(ex) * dx, torch.sign(ey) * dy
                up = torch.stack((torch.zeros_like(d), torch.zeros_like(d), torch.ones_like(d)), -1)
                n_out = torch.stack((sx, sy, torch.relu(dz)), -1)
                n_side = torch.stack((sx, sy, torch.zeros_like(d)), -1)
                n = torch.where(above.unsqueeze(-1), n_out, torch.where(beside.unsqueeze(-1), n_side, up))
                n = n / n.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        if self.coarse is not None:
            dc = self.coarse.query(x)
            use_c = dc.detach() < d.detach()
            if normal:
                with torch.no_grad():
                    e = self.coarse.res
                    g = []
                    for a in range(3):
                        off = torch.zeros(3, device=x.device)
                        off[a] = e
                        g.append(self.coarse.query(xd + off) - self.coarse.query(xd - off))
                    nc = torch.stack(g, -1)
                    nc = nc / nc.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                    n = torch.where(use_c.unsqueeze(-1), nc, n)
            d = torch.where(use_c, dc, d)
        d = d.clamp(max=self.clip)
        return (d, n) if normal else d

    @torch.no_grad()
    def query_nearest(self, x: torch.Tensor) -> torch.Tensor:
        """Distance without gradient, column under the point only plus the coarse layer: for dense scans."""
        i = ((x[..., 0] - self.ox) / self.res).round().long().clamp(0, self.nx - 1)
        j = ((x[..., 1] - self.oy) / self.res).round().long().clamp(0, self.ny - 1)
        d = x[..., 2] - self.h[i, j]
        if self.coarse is not None:
            d = torch.minimum(d, self.coarse.query_nearest(x))
        return d.clamp(max=self.clip)

    def top(self, xy: torch.Tensor) -> torch.Tensor:
        """Column top under xy (..., 2): the downward range from above (nearest cell, no gradient)."""
        i = ((xy[..., 0] - self.ox) / self.res).round().long().clamp(0, self.nx - 1)
        j = ((xy[..., 1] - self.oy) / self.res).round().long().clamp(0, self.ny - 1)
        return self.h[i, j]
