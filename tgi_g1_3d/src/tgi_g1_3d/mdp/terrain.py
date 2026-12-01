"""Terrain features for the world model, the rewards, the terminations and the critic, all from the single 3D field
(``field.py``): every quantity is a distance (and normal) at a 3D point of the body.

    soles   the 5 x 3 points of each sole, in the sole's plane: distance and whether the surface faces up. A sole
            point is supported when it is within ~3 cm of an upward-facing surface, so stepping stones and the
            ground between gaps are footholds, and a point past an edge is not
    body    clearance of every collision sphere to everything, the ground and the overhangs included. What a touch
            means depends on the sphere's role (``ROLES``); a forbidden touch ends the episode (this also ends it when
            a leg drops into a gap up to the hip)
    pelvis  height above the column under it (a downward range)

The world model's terrain input is the same thing for every contact point of the body (sole points and collision
spheres): the distance to the nearest surface and that surface's normal in the heading frame.
"""

from __future__ import annotations

import torch

from .heightmap import HeightMap
from .rotations import yaw_mat
from .sdf import StructureSDF

NOMINAL_HEIGHT = 0.75
CLR_MAX = 0.4  # clearances are clipped here (m)


class FieldFeatures:
    FOOT_X = (-0.1, 0.1, 5)  # sole spans -0.094..0.092 m around the foot site
    FOOT_Y = (-0.04, 0.04, 3)
    CRITIC_X = (-0.5, 0.9, 8)
    CRITIC_Y = (-0.4, 0.4, 5)

    # the critic's privileged 3D scan: distance to the terrain on a coarse body-centred lattice
    CRITIC3D_X = (-0.4, 1.2, 9)
    CRITIC3D_Y = (-0.6, 0.6, 7)
    CRITIC3D_Z = (-0.5, 0.75, 6)  # relative to the pelvis

    SUPPORT_TOL = 0.03

    # what touching the terrain means for a body point (collision sphere): margin of the proximity penalty (m), its
    # weight, and whether a touch ends the episode
    ROLES = {"allowed": (0.03, 0.0, False), "tolerated": (0.03, 1.0, False), "forbidden": (0.10, 1.0, True)}

    def __init__(self, hm: HeightMap, device: str, field, col_radius: torch.Tensor, col_names: list[str],
                 roles: str = "brace:allowed,shin:tolerated,thigh:tolerated"):
        """roles: "name part:role,..." over the collision spheres' names, later entries win; default role forbidden."""
        self.hm = hm
        self.field = field
        self.sdf = field.coarse if field.coarse is not None else StructureSDF.none(device)  # the overhangs alone
        self.col_radius = col_radius
        self.n_col = int(col_radius.numel())
        self.foot_grid = self._rect(self.FOOT_X, self.FOOT_Y, device)
        self.foot_center = (self.FOOT_X[2] // 2) * self.FOOT_Y[2] + self.FOOT_Y[2] // 2
        self.critic_grid = self._rect(self.CRITIC_X, self.CRITIC_Y, device)
        g = self.foot_grid
        self.sole_pts = torch.cat((g, torch.zeros_like(g[:, :1])), -1)  # (15, 3) in the foot frame
        nf = g.shape[0]
        role = ["forbidden"] * len(col_names)
        for part, r in (x.split(":") for x in roles.split(",") if x):
            assert r in self.ROLES, r
            role = [r if part in n else old for n, old in zip(col_names, role)]
        self.col_roles = role
        self.col_margin = torch.tensor([self.ROLES[r][0] for r in role], dtype=torch.float32, device=device)
        self.col_weight = torch.tensor([self.ROLES[r][1] for r in role], dtype=torch.float32, device=device)
        self.term_offset = torch.tensor([0.0 if self.ROLES[r][2] else 1.0 for r in role], device=device)
        # pelvis height (kept for the fall rule, hidden from the world model) + distance and normal per contact point
        self.wm_dim = 1 + 4 * (2 * nf + self.n_col)
        xs, ys, zs = (torch.linspace(*r, device=device) for r in (self.CRITIC3D_X, self.CRITIC3D_Y, self.CRITIC3D_Z))
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        self.critic3d_grid = torch.stack((gx.flatten(), gy.flatten(), gz.flatten()), -1)
        self.critic_dim = self.critic_grid.shape[0] + self.critic3d_grid.shape[0]

    @staticmethod
    def _rect(xr, yr, device) -> torch.Tensor:
        xs = torch.linspace(*xr, device=device)
        ys = torch.linspace(*yr, device=device)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        return torch.stack((gx.flatten(), gy.flatten()), -1)

    @staticmethod
    def _yaw2(R: torch.Tensor) -> torch.Tensor:
        return yaw_mat(R)[..., :2, :2]

    def _points(self, center_xy, R2, grid):
        # center (..., 2), R2 (..., 2, 2), grid (G, 2) -> (..., G, 2) world xy
        return center_xy.unsqueeze(-2) + (R2.unsqueeze(-3) @ grid.unsqueeze(-1)).squeeze(-1)

    def clearance(self, cp) -> torch.Tensor:
        """Distance from each collision sphere's surface to the terrain (..., n_col); differentiable."""
        return self.field.query(cp) - self.col_radius

    def wm_features(self, p, R, fp, foot_R, cp):
        """fp: foot sites (..., 2, 3); foot_R: foot rotations (..., 2, 3, 3); cp: collision sphere centres (..., n_col, 3).

        Returns (features, foot clearance (..., 2), unsupported sole share and 0 for each sole (..., 2, 2), body
        clearance (..., n_col))."""
        hb = (p[..., 2] - self.field.top(p[..., :2])).unsqueeze(-1)
        pts = fp.unsqueeze(-2) + (foot_R.unsqueeze(-3) @ self.sole_pts.unsqueeze(-1)).squeeze(-1)  # (..., 2, 15, 3)
        d, n = self.field.query(pts, normal=True)
        up = (n[..., 2] > 0.7).to(d.dtype)
        clear = d[..., self.foot_center]
        supported = torch.sigmoid((self.SUPPORT_TOL - d.abs()) / 0.01) * up
        unsupported = 1.0 - supported.mean(-1)
        unsupported = torch.stack((unsupported, torch.zeros_like(unsupported)), -1)
        dc, nc = self.field.query(cp, normal=True)
        clr = dc - self.col_radius
        dist = torch.cat((d.flatten(-2), clr), -1).clamp(-0.1, 0.3)  # (..., 30 + n_col)
        # normals in the heading frame (the model has no heading); zero where the surface is out of range
        Ht = yaw_mat(R).transpose(-1, -2)
        nrm = torch.cat((n.flatten(-3, -2), nc), -2)
        nrm = (Ht.unsqueeze(-3) @ nrm.unsqueeze(-1)).squeeze(-1) * (dist.detach() < 0.3).unsqueeze(-1)
        feats = torch.cat((hb.clamp(-1.0, 2.0), dist, nrm.flatten(-2)), -1)
        return feats, clear, unsupported, clr

    def critic_scan(self, p, R) -> torch.Tensor:
        R2 = self._yaw2(R)
        pts = self._points(p[..., :2], R2, self.critic_grid)
        scan = (p[..., 2, None] - self.field.top(pts) - NOMINAL_HEIGHT).clamp(-1.0, 1.0)
        g = self.critic3d_grid
        xy = self._points(p[..., :2], R2, g[:, :2])
        pts3 = torch.cat((xy, p[..., None, 2:3] + g[:, 2:3]), -1)
        return torch.cat((scan, self.field.query_nearest(pts3.detach()).clamp(-0.1, CLR_MAX)), -1)
