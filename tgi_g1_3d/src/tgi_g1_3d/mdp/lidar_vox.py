"""The policy's 3D perception: a voxel occupancy grid from two torso LiDARs, ray-cast from a state.

The perception of 3DG1Loco (arXiv 2511.14625):
- two torso LiDARs (front and back), each a 128 x 128 ray grid, elevation and azimuth linspace(-96, 96 deg); the back
  sensor's rays are mirrored in x and y; the robot's own body is in the scan;
- the returns of ONE scan (no fusion over time), in the torso frame (full rotation, not yaw-aligned), offset by
  +0.2 m in z, voxelized to a 32 x 32 x 40 binary occupancy at 5 cm: x, y in [-0.8, 0.8] m, z in [-1.2, 0.8] m of the
  torso; front and back grids merged (OR);
- domain randomization: 1 cm Gaussian hit noise per axis, per-episode sensor pose error (0.5 cm, 1 deg), 2 % voxel
  dropout, 10 Hz scans (every 5 policy steps, zero-order hold in between), latency of 0 or 1 scans (drawn per
  episode);
- encoder: a 2D CNN with the 40 height slices as channels (``world_model/networks.py VoxelEncoder``).

Here both sensors scan on the same step, dropout is applied once to the merged grid, and self-returns come from the
robot's collision spheres (spheres that contain a sensor are ignored).

The scan is a function of the state and the static terrain mesh (floor + overhangs), so the simulator and imagination
compute the observation the same way: in imagination the scans are cast from imagined states, and the scans before
the rollout from the replayed states. The 40 bits of a column are packed 6 per value (exact small integers).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import warp as wp

MOUNTS = ((0.12734, 0.00007, 0.17622), (-0.11284, -0.0004, 0.17493))  # front, back (torso_link frame)
NX = NY = 32
NZ = 40
RES = 0.05
X0 = -0.8  # x, y in [-0.8, 0.8]
Z0 = -1.0  # after the +0.2 m offset: torso z in [-1.2, 0.8]
Z_OFFSET = 0.2
NCHUNK = (NZ + 5) // 6  # 7
_NX, _NY, _NZ = wp.constant(NX), wp.constant(NY), wp.constant(NZ)
_RES, _X0, _Z0, _ZOFF = wp.constant(RES), wp.constant(X0), wp.constant(Z0), wp.constant(Z_OFFSET)


@wp.kernel
def _scan_kernel(mesh: wp.uint64, tp: wp.array(dtype=wp.vec3), tR: wp.array(dtype=wp.mat33),
                 mount: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), per_sensor: int, max_range: float,
                 sph: wp.array2d(dtype=wp.vec3), rad: wp.array(dtype=float), out: wp.array2d(dtype=float)):
    """Range of each ray (or -1): first hit on the terrain mesh or on the robot's own spheres."""
    b, r = wp.tid()
    s = r / per_sensor
    R = tR[b]
    o = tp[b] + R * mount[s]
    d = R * dirs[r]
    t = max_range
    hit = int(0)
    q = wp.mesh_query_ray(mesh, o, d, max_range)
    if q.result:
        t = q.t
        hit = 1
    for k in range(rad.shape[0]):
        rr = rad[k]
        oc = sph[b, k] - o
        cc = wp.dot(oc, oc) - rr * rr
        if cc > 0.0:  # a sphere around the sensor never returns
            tc = wp.dot(oc, d)
            if tc > 0.0:
                d2 = wp.dot(oc, oc) - tc * tc
                if d2 < rr * rr:
                    th = tc - wp.sqrt(rr * rr - d2)
                    if th < t:
                        t = th
                        hit = 1
    if hit == 1:
        out[b, r] = t
    else:
        out[b, r] = -1.0


@wp.kernel
def _scan_vox_kernel(mesh: wp.uint64, tp: wp.array(dtype=wp.vec3), tR: wp.array(dtype=wp.mat33),
                     mount: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), per_sensor: int, max_range: float,
                     sph: wp.array2d(dtype=wp.vec3), rad: wp.array(dtype=float), err: wp.array2d(dtype=float),
                     use_err: int, sigma: float, seed: int, occ: wp.array2d(dtype=wp.uint8)):
    """The scan straight into the occupancy (B, NZ * NX * NY): each ray's hit in the torso frame, with the hit noise and
    the episode's sensor pose error, sets its voxel (same model as the torch path of LidarVoxels._cast_ref)."""
    b, r = wp.tid()
    s = r / per_sensor
    R = tR[b]
    o = tp[b] + R * mount[s]
    d = R * dirs[r]
    t = max_range
    hit = int(0)
    q = wp.mesh_query_ray(mesh, o, d, max_range)
    if q.result:
        t = q.t
        hit = 1
    for k in range(rad.shape[0]):
        rr = rad[k]
        oc = sph[b, k] - o
        cc = wp.dot(oc, oc) - rr * rr
        if cc > 0.0:
            tc = wp.dot(oc, d)
            if tc > 0.0:
                d2 = wp.dot(oc, oc) - tc * tc
                if d2 < rr * rr:
                    th = tc - wp.sqrt(rr * rr - d2)
                    if th < t:
                        t = th
                        hit = 1
    if hit == 0:
        return
    p = mount[s] + dirs[r] * t  # torso frame
    if sigma > 0.0:
        st = wp.rand_init(seed, b * dirs.shape[0] + r)
        p = p + sigma * wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
    if use_err == 1:  # small-angle rotation (I + W) then the offset
        rx = err[b, 3]
        ry = err[b, 4]
        rz = err[b, 5]
        p = wp.vec3(p[0] - rz * p[1] + ry * p[2] + err[b, 0],
                    rz * p[0] + p[1] - rx * p[2] + err[b, 1],
                    -ry * p[0] + rx * p[1] + p[2] + err[b, 2])
    ix = int(wp.floor((p[0] - _X0) / _RES))
    iy = int(wp.floor((p[1] - _X0) / _RES))
    iz = int(wp.floor((p[2] + _ZOFF - _Z0) / _RES))
    if ix < 0 or ix >= _NX or iy < 0 or iy >= _NY or iz < 0 or iz >= _NZ:
        return
    occ[b, (iz * _NX + ix) * _NY + iy] = wp.uint8(1)  # benign race: every writer stores 1


STEPS_PER_SCAN = 5  # 10 Hz scans at 50 Hz policy steps
HISTORY = 2  # scans before the newest that imagination restores from the replay buffer at its start


class LidarVoxels:
    def __init__(self, mesh, device: str, col_radius: torch.Tensor, n_rays: int = 128, max_range: float = 2.0,
                 hit_sigma: float = 0.01, pos_sigma: float = 0.005, rot_sigma_deg: float = 1.0,
                 hole_prob: float = 0.02, delay=(0, 1)):
        """mesh: trimesh of everything the LiDARs see (floor + overhangs), world frame. max_range 2 m: the grid's
        farthest corner is 1.85 m from either sensor, so longer rays add nothing. delay: the observed scan is this many
        scans before the newest (drawn per episode)."""
        dev = self.device = device
        self.mesh = wp.Mesh(points=wp.array(np.asarray(mesh.vertices, np.float32), dtype=wp.vec3, device=dev),
                            indices=wp.array(np.asarray(mesh.faces, np.int32).flatten(), dtype=wp.int32, device=dev))
        self._streams = {}
        self.max_range, self.hit_sigma, self.pos_sigma = max_range, hit_sigma, pos_sigma
        self.rot_sigma = math.radians(rot_sigma_deg)
        self.hole_prob, self.delay = hole_prob, delay
        a = torch.deg2rad(torch.linspace(-96.0, 96.0, n_rays))
        v, h = torch.meshgrid(a, a, indexing="ij")
        front = torch.stack((v.cos() * h.cos(), v.cos() * h.sin(), v.sin()), -1).reshape(-1, 3)
        back = front * torch.tensor([-1.0, -1.0, 1.0])
        self.dirs = torch.cat((front, back)).contiguous().to(dev)
        self.mounts = torch.tensor(MOUNTS, device=dev)
        self.ray_mount = self.mounts.repeat_interleave(n_rays * n_rays, 0)
        self.per_sensor = n_rays * n_rays
        self.P = 2 * self.per_sensor
        self.rad = col_radius.float().contiguous().to(dev)
        self.G = NX * NY
        self.dim = NCHUNK * self.G
        self.D = max(delay) + 2  # ring of scans
        self.shifts = (2 ** torch.arange(6, device=dev)).view(1, 1, 6, 1)

    def _stream(self):
        """Warp stream of the calling thread's torch stream: the cast is ordered with the torch operations around
        it, also when the simulator thread and the update thread (each on its own stream) both cast."""
        if not str(self.device).startswith("cuda"):
            return None  # CPU: no streams
        ts = torch.cuda.current_stream(self.device)
        key = ts.cuda_stream
        if key not in self._streams:
            self._streams[key] = wp.stream_from_torch(ts)
        return self._streams[key]

    # ------------------------------------------------------------------ state
    def new_state(self, n: int) -> dict:
        dev = self.device
        return {"ring": torch.zeros(n, self.D, self.dim, dtype=torch.uint8, device=dev),
                "head": torch.zeros(n, dtype=torch.long, device=dev),
                "count": torch.zeros(n, dtype=torch.long, device=dev),
                "delay": torch.randint(self.delay[0], self.delay[1] + 1, (n,), device=dev),
                "odom": self.sample_odom(n)}

    def sample_odom(self, n: int) -> torch.Tensor:
        """Per-episode sensor pose error: (dx, dy, dz, rx, ry, rz)."""
        s = torch.tensor([self.pos_sigma] * 3 + [self.rot_sigma] * 3, device=self.device)
        return torch.randn(n, 6, device=self.device) * s

    def advance(self, st: dict, new: torch.Tensor, noise: bool = True):
        """New episodes (``new``) start with an empty ring and a new delay and sensor pose error."""
        st["count"] = torch.where(new, torch.zeros_like(st["count"]), st["count"])
        st["ring"] = torch.where(new.view(-1, 1, 1), torch.zeros_like(st["ring"]), st["ring"])
        st["delay"] = torch.where(new, torch.randint_like(st["delay"], self.delay[0], self.delay[1] + 1), st["delay"])
        if noise:
            st["odom"] = torch.where(new.unsqueeze(-1), self.sample_odom(len(new)), st["odom"])
        else:
            st["odom"] = torch.where(new.unsqueeze(-1), torch.zeros_like(st["odom"]), st["odom"])

    # ------------------------------------------------------------------ one scan
    @torch.no_grad()
    def cast(self, torso_p, torso_R, cp, noise: bool = True, err: torch.Tensor | None = None, chunk: int = 256):
        """Packed occupancy (B, dim) uint8 of one scan from the given torso poses; cp: the robot's collision sphere
        centres (B, K, 3) (self-returns); err: the per-episode sensor pose error."""
        out = []
        for i in range(0, torso_p.shape[0], chunk):
            e = err[i : i + chunk] if (err is not None and noise) else None
            out.append(self._cast(torso_p[i : i + chunk], torso_R[i : i + chunk], cp[i : i + chunk], noise, e))
        if not out:
            return torch.zeros(0, self.dim, dtype=torch.uint8, device=self.device)
        return torch.cat(out)

    def _cast(self, tp, tR, cp, noise, err):
        """Fused path: the ray kernel writes the voxels (the post-processing in torch was ~94 % of the scan's time)."""
        B, dev = tp.shape[0], self.device
        occ = torch.zeros(B, NZ * self.G, dtype=torch.uint8, device=dev)
        e = err.float().contiguous() if err is not None else torch.zeros(B, 6, device=dev)
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if noise else 0
        wp.launch(_scan_vox_kernel, dim=(B, self.P),
                  inputs=[self.mesh.id, wp.from_torch(tp.detach().float().contiguous(), dtype=wp.vec3),
                          wp.from_torch(tR.detach().float().contiguous(), dtype=wp.mat33),
                          wp.from_torch(self.mounts, dtype=wp.vec3), wp.from_torch(self.dirs, dtype=wp.vec3),
                          self.per_sensor, float(self.max_range),
                          wp.from_torch(cp.detach().float().contiguous(), dtype=wp.vec3), wp.from_torch(self.rad),
                          wp.from_torch(e), int(err is not None), float(self.hit_sigma if noise else 0.0), seed],
                  outputs=[wp.from_torch(occ)], device=dev, stream=self._stream())
        occ = occ.view(B, NZ, self.G).bool()
        if noise and self.hole_prob > 0:
            occ = occ & (torch.rand(B, NZ, self.G, device=dev) >= self.hole_prob)
        return self.pack(occ)

    def _cast_ref(self, tp, tR, cp, noise, err):
        """Reference (torch post-processing), for tests."""
        B, dev = tp.shape[0], self.device
        t = torch.zeros(B, self.P, device=dev)
        wp.launch(_scan_kernel, dim=(B, self.P),
                  inputs=[self.mesh.id, wp.from_torch(tp.detach().float().contiguous(), dtype=wp.vec3),
                          wp.from_torch(tR.detach().float().contiguous(), dtype=wp.mat33),
                          wp.from_torch(self.mounts, dtype=wp.vec3), wp.from_torch(self.dirs, dtype=wp.vec3),
                          self.per_sensor, float(self.max_range),
                          wp.from_torch(cp.detach().float().contiguous(), dtype=wp.vec3), wp.from_torch(self.rad)],
                  outputs=[wp.from_torch(t)], device=dev, stream=self._stream())
        valid = t > 0
        pts = self.ray_mount + self.dirs * t.clamp(min=0).unsqueeze(-1)  # torso frame (B, P, 3)
        if noise:
            pts = pts + self.hit_sigma * torch.randn_like(pts)
            if err is not None:  # the sensor's pose is known only up to a per-episode error
                rx, ry, rz = err[:, 3], err[:, 4], err[:, 5]
                z = torch.zeros_like(rx)
                W = torch.stack((torch.stack((z, -rz, ry), -1), torch.stack((rz, z, -rx), -1),
                                 torch.stack((-ry, rx, z), -1)), -2)
                Rn = torch.eye(3, device=dev) + W  # small angles
                pts = (Rn.unsqueeze(1) @ pts.unsqueeze(-1)).squeeze(-1) + err[:, None, :3]
        ix = torch.floor((pts[..., 0] - X0) / RES).long()
        iy = torch.floor((pts[..., 1] - X0) / RES).long()
        iz = torch.floor((pts[..., 2] + Z_OFFSET - Z0) / RES).long()
        keep = valid & (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (iz >= 0) & (iz < NZ)
        occ = torch.zeros(B * NZ * self.G, dtype=torch.bool, device=dev)
        lin = ((torch.arange(B, device=dev).unsqueeze(-1) * NZ + iz) * NX + ix) * NY + iy
        occ[lin[keep]] = True
        occ = occ.view(B, NZ, self.G)
        if noise and self.hole_prob > 0:
            occ = occ & (torch.rand(B, NZ, self.G, device=dev) >= self.hole_prob)
        return self.pack(occ)

    def pack(self, occ: torch.Tensor) -> torch.Tensor:
        """(B, NZ, G) bool -> (B, NCHUNK * G) uint8: chunk c holds slices 6c..6c+5 as bits 0..5 (chunk outer)."""
        B = occ.shape[0]
        x = torch.zeros(B, NCHUNK * 6, self.G, dtype=torch.uint8, device=occ.device)
        x[:, :NZ] = occ.to(torch.uint8)
        x = (x.view(B, NCHUNK, 6, self.G) * self.shifts.to(torch.uint8)).sum(2, dtype=torch.uint8)
        return x.flatten(1)

    def unpack(self, x: torch.Tensor) -> torch.Tensor:
        v = x.reshape(-1, NCHUNK, 1, self.G).round().long()
        bits = torch.bitwise_and(torch.bitwise_right_shift(v, torch.arange(6, device=x.device).view(1, 1, 6, 1)), 1)
        return bits.reshape(-1, NCHUNK * 6, NX, NY)[:, :NZ].float()

    def fuse(self, st: dict, ids: torch.Tensor, grid: torch.Tensor):
        """Push one scan per robot ``ids`` into its ring (no fusion over time: the observation is one scan)."""
        if len(ids) == 0:
            return
        h = (st["head"][ids] + 1) % self.D
        st["ring"][ids, h] = grid
        st["head"][ids] = h
        st["count"][ids] = st["count"][ids] + 1

    # ------------------------------------------------------------------ observation
    def observe(self, st: dict) -> torch.Tensor:
        """The scan ``delay`` scans before the newest (zeros before the first scan of an episode), (B, dim)."""
        n = st["ring"].shape[0]
        lag = torch.minimum(st["delay"], (st["count"] - 1).clamp(min=0))
        slot = (st["head"] - lag) % self.D
        out = st["ring"][torch.arange(n, device=self.device), slot].float()
        return out * (st["count"] > 0).unsqueeze(-1)

    def rebuild(self, st: dict, ok, cast, chunk: int = 2048):
        """Imagination's start: the remembered scans (B, F) (oldest first) cast from the replayed states;
        ok (B, F): the scan's state is in the buffer and in the same episode; cast(b, k): the scans of rollouts b, k."""
        B, F = ok.shape
        st["ring"].zero_()
        b_all, k_all = ok.nonzero(as_tuple=True)
        for s in range(0, len(b_all), chunk):
            b, k = b_all[s : s + chunk], k_all[s : s + chunk]
            grid = cast(b, k)
            st["ring"][b, k % self.D] = grid
        st["head"] = torch.full((B,), (F - 1) % self.D, dtype=torch.long, device=self.device)
        st["count"] = ok.long().sum(1)

    def mirror(self, e: torch.Tensor) -> torch.Tensor:
        """Left/right mirror: y -> -y (the 32-cell y axis flipped)."""
        return e.reshape(*e.shape[:-1], NCHUNK, NX, NY).flip(-1).reshape(e.shape)
