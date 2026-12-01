"""Goal-position command on every terrain tile.

Goal record ("cmd", CMD_DIM = 4), per environment, stored in the replay buffer and carried through imagination:

    0, 1   goal x, y (world)
    2      time elapsed on this goal (s)          (advance(): + dt per imagined step)
    3      time allotted to this goal (s)

The policy sees ``obs`` (3 values, in the command slot of the base env's proprioception): goal x, y in the pelvis yaw
frame (m, norm clamped to 6 m) and the time left for this goal (s, [0, 15]). Both are functions of the (imagined)
pelvis pose, so in imagination the goal-relative position evolves with the world model's predicted base motion and the
progress reward is differentiable through the rollout.

Goal sites: N_SITES per tile on a square ring (Chebyshev distance ``ring`` from the tile centre, inside the 0.5 m
seam band), so the robot has to cross the tile's content (stones, gaps, bars, ledges) from the centre spawn. Each
site is moved to the nearest valid point within 0.4 m, else dropped: valid = not in a pit or gap (height not more
than 0.15 m below the highest ground within 0.2 m) and not in the seam band.

Travel direction: the straight line to the goal, detached; the progress reward's gradient comes through the velocity.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .rotations import yaw_mat

CMD_DIM = 4
N_SITES = 16
OBS_SIGN = (1.0, -1.0, 1.0)  # mirror (left / right) of the 3 command inputs: goal x, goal y, time left
OBS_MAX_DIST, OBS_MAX_T = 6.0, 15.0


class Goal3D:
    def __init__(self, gen, hm, device: str, ring=(2.9, 3.3), speed: float = 0.6, reach: float = 0.3, hold: float = 1.0,
                 seed: int = 0):
        R, C = gen.cfg.num_rows, gen.cfg.num_cols
        self.R, self.C, self.size = R, C, float(gen.cfg.size[0])
        self.dev, self.speed, self.reach, self.hold = device, speed, reach, hold
        self.corner0 = torch.tensor(gen.corner_xy, device=device, dtype=torch.float32)
        rng = np.random.default_rng(seed + 977)
        S = N_SITES
        # ---- nominal sites on the ring, tile-local
        th = (np.arange(S) + 0.5 * rng.uniform(-1, 1, (R, C, S))) * 2 * math.pi / S
        r = rng.uniform(ring[0], ring[1], (R, C, S))
        u = np.stack((np.cos(th), np.sin(th)), -1)
        u = u / np.abs(u).max(-1, keepdims=True)  # Chebyshev ring
        nominal = torch.tensor(self.size / 2 + r[..., None] * u, device=device, dtype=torch.float32)  # (R, C, S, 2)
        # ---- validate / move the sites: nearest valid candidate within 0.4 m
        k = torch.arange(-4, 5, device=device, dtype=torch.float32) * 0.1
        off = torch.stack(torch.meshgrid(k, k, indexing="ij"), -1).reshape(-1, 2)
        off = off[off.norm(dim=-1).argsort()]  # nearest first
        cand = nominal.unsqueeze(-2) + off  # (R, C, S, K, 2) tile-local
        rc = torch.stack(torch.meshgrid(torch.arange(R, device=device), torch.arange(C, device=device), indexing="ij"), -1)
        corner = self.corner0 + rc.float() * self.size  # (R, C, 2)
        w = cand + corner[:, :, None, None, :]
        ang = torch.arange(8, device=device) * (math.pi / 4)
        ring8 = 0.2 * torch.stack((torch.cos(ang), torch.sin(ang)), -1)
        h0 = hm.query(w)
        hmax = hm.query(w.unsqueeze(-2) + ring8).amax(-1)
        ok = h0 > torch.maximum(hmax, h0) - 0.15  # not in a pit or a gap
        inside = (cand > 0.55).all(-1) & (cand < self.size - 0.55).all(-1)
        ok &= inside
        first = torch.where(ok.any(-1), ok.float().argmax(-1), torch.zeros_like(ok[..., 0], dtype=torch.long))
        self.site_ok = ok.any(-1)  # (R, C, S)
        local = torch.gather(cand, 3, first[..., None, None].expand(R, C, S, 1, 2)).squeeze(3)
        self.sites = local + corner[:, :, None, :]  # world xy (R, C, S, 2)
        n_ok = self.site_ok.sum(-1)
        print(f"[goal] {S} goal sites per tile on the ring {ring[0]:.2f}-{ring[1]:.2f} m: valid per tile min "
              f"{int(n_ok.min())} mean {float(n_ok.float().mean()):.1f}; tiles without a valid site "
              f"{int((n_ok == 0).sum())}", flush=True)

    # ------------------------------------------------------------------ geometry (simulator and imagination)
    def direction(self, p: torch.Tensor, cmd: torch.Tensor):
        """(unit travel direction (detached), straight-line distance to the goal)."""
        d = cmd[..., 0:2] - p[..., :2]
        dist = d.norm(dim=-1)
        e = d / dist.unsqueeze(-1).clamp(min=1e-6)
        return e.detach(), dist

    def obs(self, S, cmd: torch.Tensor) -> torch.Tensor:
        """The policy's 3 command inputs: goal x, y in the pelvis yaw frame (norm <= 6 m), time left (s, 0-15)."""
        p, R = S[0], S[1]
        d = cmd[..., 0:2] - p[..., :2]
        n = d.norm(dim=-1, keepdim=True)
        d = d * (OBS_MAX_DIST / n.clamp(min=OBS_MAX_DIST))
        H = yaw_mat(R)[..., :2, :2]
        db = (H.transpose(-1, -2) @ d.unsqueeze(-1)).squeeze(-1)
        t_left = (cmd[..., 3:4] - cmd[..., 2:3]).clamp(0.0, OBS_MAX_T)
        return torch.cat((db, t_left), -1)

    def advance(self, cmd: torch.Tensor, dt: float) -> torch.Tensor:
        return torch.cat((cmd[..., 0:2], cmd[..., 2:3] + dt, cmd[..., 3:]), -1)

    def stand(self, cmd: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """A record whose goal is where the robot stands (imagined standing episodes, --imag_stand)."""
        z = torch.zeros_like(cmd[..., :1])
        return torch.cat((p[..., :2].detach(), z, z + 10.0), -1)

    def vel_ref(self, p, R, cmd) -> torch.Tensor:
        """Nominal velocity (body yaw frame, xy): speed x travel direction, 0 once reached (logged as vel_err)."""
        e, dist = self.direction(p, cmd)
        v = e * (self.speed * (dist > self.reach).float()).unsqueeze(-1)
        H = yaw_mat(R)[..., :2, :2]
        return (H.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)

    # ------------------------------------------------------------------ sampling (simulator)
    @torch.no_grad()
    def sample(self, row, col, xy, min_dist: float = 2.5, travel: torch.Tensor | None = None, max_path: float = 7.0):
        """New goal records for envs on tiles (row, col) at world xy: a valid site of the tile at least ``min_dist`` away
        and at most ``max_path`` away (relaxed in that order when no site qualifies; ``travel``: prefer the site whose
        bearing is nearest that angle). Returns (cmd (n, 4), fallback (n,) bool: the tile has no valid site and the goal
        is where the robot stands)."""
        n = row.shape[0]
        sites = self.sites[row, col]  # (n, S, 2)
        ok = self.site_ok[row, col]
        dist = (sites - xy.unsqueeze(1)).norm(dim=-1)
        w = ok
        for cond in (ok & (dist <= max_path), ok & (dist >= min_dist) & (dist <= max_path)):
            w = torch.where(cond.any(-1, keepdim=True), cond, w)
        w = w.float()
        if travel is not None:
            b = torch.atan2(sites[..., 1] - xy[:, None, 1], sites[..., 0] - xy[:, None, 0])
            w = w * torch.exp(4.0 * torch.cos(b - travel.unsqueeze(-1)))
        fallback = ~ok.any(-1)
        w = torch.where(fallback.unsqueeze(-1), torch.ones_like(w), w)
        s = torch.multinomial(w, 1).squeeze(-1)
        goal = sites[torch.arange(n, device=self.dev), s]
        goal = torch.where(fallback.unsqueeze(-1), xy, goal)
        z = torch.zeros(n, device=self.dev)
        L = (goal - xy).norm(dim=-1)
        rec = torch.stack((goal[:, 0], goal[:, 1], z, 2.0 + 1.5 * L / self.speed), -1)  # time allotted
        return rec, fallback
