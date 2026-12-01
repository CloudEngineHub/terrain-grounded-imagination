"""World model (dynamics + foot-contact head), policy (with the LiDAR voxel encoder), and critic."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..constants import NUM_J
from ..mdp.mdp import INV_DIM, XI_N_DIM, invariant_features
from ..mdp.rotations import so3_exp, so3_log, yaw_mat


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        # in place: buffers keep their addresses (CUDA-graph replays read them by address)
        self.var.copy_((self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot)
        self.mean += delta * n / tot
        self.count.copy_(tot)

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)


DYN_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J
NUM_FEET = 2
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic s_{t+1} = f(s_t, a_t, xi) on frame-local increments, plus foot-contact logits c_{t+1}."""

    def __init__(self, terrain_dim: int, hidden=(1024, 1024, 1024)):
        super().__init__()
        self.in_dim = INV_DIM + terrain_dim + 2 * NUM_J + XI_N_DIM
        self.net = mlp(self.in_dim, list(hidden), DYN_OUT + NUM_FEET, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(DYN_OUT, eps=1e-4)

    def inputs(self, S, tf, a, a_prev, xi_n):
        """tf: terrain features; a_prev: previous action (matters under actuation delay)."""
        return torch.cat((invariant_features(S), tf, a, a_prev, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            ((H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ R1),
             (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1), (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1), q1 - q, qd1 - qd), -1)  # fmt: skip

    def step(self, S, tf, a, a_prev, xi_n):
        """Returns (S1, contact_logits of S1)."""
        p, R, v, w, q, qd = S
        y = run_mlp(self.net, self.in_norm(self.inputs(S, tf, a, a_prev, xi_n)))
        d = y[..., :DYN_OUT] * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        return (p1, R1, v1, w1, q + dq, qd + dqd), y[..., DYN_OUT:]

    @staticmethod
    def state_error(S_hat, S):
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            ((H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1), so3_log(Rt @ Rh),
             (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1), (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1), qh - q, qdh - qd), -1)  # fmt: skip


class VoxelEncoder(nn.Module):
    """Encoder of the LiDAR voxel occupancy (``mdp/lidar_vox.py``, packed 6 slices per value): the 40 height slices of the
    32 x 32 grid as channels of a 2D CNN, Conv(40, 8, 3, s2, p1) - Mish - Conv(8, 8) - Mish - Conv(8, 8) - Mish, flatten
    (8 x 4 x 4), Linear(128, 64) - Mish - LayerNorm - Linear(64, 64). Orthogonal init, gain 0.1, zero biases."""

    def __init__(self, shape=(40, 32, 32), out_dim: int = 64):
        super().__init__()
        nz, nx, ny = shape
        self.nz, self.nx, self.ny = nz, nx, ny
        self.nchunk = (nz + 5) // 6
        s2 = lambda n: (n - 1) // 2 + 1  # noqa: E731
        f = s2(s2(s2(nx))) * s2(s2(s2(ny)))
        self.cnn = nn.ModuleList([nn.Sequential(
            nn.Conv2d(nz, 8, 3, 2, 1), nn.Mish(), nn.Conv2d(8, 8, 3, 2, 1), nn.Mish(), nn.Conv2d(8, 8, 3, 2, 1), nn.Mish(),
            nn.Flatten(), nn.Linear(8 * f, out_dim), nn.Mish(), nn.LayerNorm(out_dim), nn.Linear(out_dim, out_dim))])
        for m in self.cnn.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, 0.1)
                nn.init.zeros_(m.bias)
        self.register_buffer("shifts", torch.arange(6, dtype=torch.uint8).view(1, 1, 6, 1), persistent=False)
        self.in_dim = self.nchunk * nx * ny
        self.out_dim = out_dim

    def _cnn(self, x: torch.Tensor) -> torch.Tensor:
        v = x.reshape(-1, self.nchunk, 1, self.nx * self.ny).float().round().to(torch.uint8)
        bits = torch.bitwise_and(torch.bitwise_right_shift(v, self.shifts), 1).reshape(-1, self.nchunk * 6, self.nx, self.ny)
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32
        return self.cnn[0](bits[:, : self.nz].to(dt))  # bf16 bits under autocast: half the memory, exact

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x = x[..., : self.in_dim].reshape(-1, self.in_dim)
        if torch.is_grad_enabled() and self.training:  # imagination: keep only the packed input for backward
            out = torch.utils.checkpoint.checkpoint(self._cnn, x, use_reentrant=False)
        else:
            out = self._cnn(x)
        return out.reshape(*lead, -1)


class Policy(nn.Module):
    """Deployable MLP over the proprioception and the encoded LiDAR voxels, with built-in normalization."""

    def __init__(self, obs_dim: int, vox_shape=(40, 32, 32), hidden=(512, 256, 128)):
        super().__init__()
        self.hist, self.obs_dim = 1, obs_dim
        self.cloud = VoxelEncoder(vox_shape)  # (the name of the checkpoint keys)
        self.vox_dim = self.cloud.in_dim
        self.net = mlp(obs_dim + self.cloud.out_dim, list(hidden), NUM_J)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.extra_norm = RunningNorm(1)  # unused (no normalized exteroception); kept for the checkpoint layout

    def _head(self, x: torch.Tensor, vox: torch.Tensor) -> torch.Tensor:
        # (the voxels keep their dtype: under autocast only the CNN's half-precision copy stays in the graph)
        return self.net(torch.cat((x, self.cloud(vox)), -1))

    def forward(self, obs_hist: torch.Tensor, vox: torch.Tensor) -> torch.Tensor:
        """obs_hist (..., 1, obs_dim); vox (..., vox_dim): the packed occupancy."""
        x = self.obs_norm(obs_hist).flatten(-2)
        if AMP_DTYPE is None:
            return self._head(x, vox)
        with torch.autocast("cuda", dtype=AMP_DTYPE):
            return self._head(x, vox).float()


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden=(512, 256)):
        super().__init__()
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x):
        return run_mlp(self.net, self.norm(x)).squeeze(-1)
