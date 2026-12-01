"""Differentiable MDP heads shared by the simulator and imagination: state, rewards and terminations.

State ``S = (p, R, v, w, q, qd)``: pelvis position, rotation, linear and angular velocity, joint positions and
velocities. Contact-dependent rewards use the world model's foot-contact probabilities and the 3D terrain field at
the soles and the body's collision spheres. The command is a goal position (``goal.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..constants import NUM_J, POSE_STD, match_values
from .interface import JointMap, policy_proprio
from .kinematics import G1Kinematics
from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, yaw_mat
from .terrain import FieldFeatures

INV_DIM = 6 + 3 + 3 + NUM_J + NUM_J  # height comes from the terrain features


@dataclass
class RewardCfg:
    std_lin: float = math.sqrt(0.25)
    std_ang: float = math.sqrt(0.5)
    w_upright: float = 0.25
    std_upright: float = math.sqrt(0.2)
    w_pose: float = 2.5  # at the goal only (the base env's stand_still)
    w_limits: float = -1.0
    w_action_rate: float = -0.1
    w_clearance: float = -2.0  # only swing feet below the target height above the terrain
    clearance_target: float = 0.1
    w_slip: float = -0.1
    w_body_ang_vel: float = -0.05
    w_gait: float = 0.25
    w_foothold: float = -3.0  # contact x unsupported sole share
    w_still: float = -1.0  # at the goal: per foot out of contact
    # the base env's joint-deviation L1 regularizers (fpm/env_cfg.py RewardsCfg)
    w_dev_waist: float = -1.0
    w_dev_hip: float = -1.0
    w_dev_arms: float = -0.1
    # weak lin_vel_z and ang_vel_xy penalties as in the base env
    w_lin_z: float = -0.5
    w_ang_xy: float = -0.05
    cmd_threshold: float = 0.05
    walking_threshold: float = 0.05
    running_threshold: float = 1.5
    term_angle: float = 0.7  # tilt termination (rad), the base env's limit
    term_height: float = 0.3  # pelvis height above the ground below which an episode ends
    # per collision sphere, relu(margin - clearance) / margin, margin and weight by its role (terrain.ROLES)
    w_collide: float = -1.0
    term_clear: float = 0.0  # terminate when a forbidden collision sphere is closer than this to the terrain (m)
    # goal command (goal.py)
    w_progress: float = 3.0  # (1 + speed along the goal direction / goal speed) / 2, clamped to [0, 1]; 1 once reached
    w_goal_near: float = 1.0  # exp(-(distance / 0.5)^2)
    w_goal_still: float = 1.0  # once reached: exp(-|v_xy|^2 / std_lin^2) + exp(-w_z^2 / std_ang^2)
    w_face: float = 1.0  # (1 + cos(heading - travel direction)) / 2 while more than 0.5 m from the goal, else 1
    w_overspeed: float = -1.0  # per 0.4 m/s above goal speed + 0.3 m/s, capped at 1


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13:42], x[..., 42:71]


def invariant_features(S) -> torch.Tensor:
    """Heading/position-invariant features: tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (mat_to_6d(H.transpose(-1, -2) @ R), (Rt @ v.unsqueeze(-1)).squeeze(-1), (Rt @ w.unsqueeze(-1)).squeeze(-1),
         q, qd), -1)  # fmt: skip


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    """Dynamics-relevant context only; the encoder bias (xi[4:33]) only affects observations."""
    e = xi[..., 4 + NUM_J :]
    return torch.cat(((xi[..., :1] - 0.75) / 0.45, xi[..., 1:4] / 0.03, e[..., 0:1] / 0.15 - 1, e[..., 1:2] / 0.075 - 1,
                      (e[..., 2:3] - 1.1) / 0.4, e[..., 3:4] / 2 - 1, (e[..., 4:5] - 1) / 2), -1)  # fmt: skip


XI_N_DIM = 9


class MDP:
    def __init__(self, kin: G1Kinematics, terrain: FieldFeatures, goal, default_q: torch.Tensor, joint_names: list[str],
                 soft_lo: torch.Tensor, soft_hi: torch.Tensor, action_scale: torch.Tensor,
                 cfg: RewardCfg = RewardCfg()):
        """goal: the simulator's Goal3D (goal.py)."""
        self.kin, self.terrain, self.goal, self.cfg = kin, terrain, goal, cfg
        self.default_q = default_q
        self.action_scale = action_scale
        self.soft_lo, self.soft_hi = soft_lo, soft_hi
        dev = default_q.device
        self.jmap = JointMap(joint_names, dev)
        import re

        def mask(pat):
            return torch.tensor([1.0 if re.fullmatch(pat, n) else 0.0 for n in joint_names], device=dev)

        self.m_waist = mask(r"waist.*")
        self.m_hip = mask(r".*_hip_(roll|yaw)_joint")
        self.m_arms = mask(r".*_(shoulder_.*|elbow|wrist_.*)_joint")
        self.q0_isaac = self.jmap.to_isaac(default_q)
        self.std = {k: torch.tensor(match_values(POSE_STD[k], joint_names), device=dev)
                    for k in ("std_standing", "std_walking", "std_running")}
        self.critic_dim = INV_DIM + terrain.wm_dim + 2 + 6 + 3 + XI_N_DIM + terrain.critic_dim
        self.lidar = None  # mdp/lidar_vox.LidarVoxels: the policy's perception (policy_io.build_mdp)

    def _fk(self, S):
        p, R, v, w, q, qd = S
        return self.kin.forward(p, R, v, w, q, qd, collision=True)

    def context(self, S) -> dict:
        p, R = S[0], S[1]
        fp, fv, rot, bpos, cp = self._fk(S)
        tf, clear, unsup, clr = self.terrain.wm_features(p, R, fp, rot[..., 1:3, :, :], cp)
        return {"fp": fp, "fv": fv, "rot": rot, "bpos": bpos, "tf": tf, "clear": clear, "unsup": unsup, "hb": tf[..., 0],
                "torso_p": bpos[..., 0, :], "torso_R": rot[..., 0, :, :], "cp": cp, "clr": clr}

    def wm_terrain(self, S) -> torch.Tensor:
        """Only the world model's terrain input ``context(S)["tf"]``."""
        p, R = S[0], S[1]
        fp, fv, rot, bpos, cp = self._fk(S)
        return self.terrain.wm_features(p, R, fp, rot[..., 1:3, :, :], cp)[0]

    def min_clearance(self, S) -> torch.Tensor:
        """Smallest clearance of the forbidden collision spheres to the terrain (...,): the contact termination."""
        return (self.terrain.clearance(self._fk(S)[4]) + self.terrain.term_offset).amin(-1)

    def proprio(self, S, a_prev_mj, cmd, xi, noise: bool = True) -> torch.Tensor:
        """Policy proprioception (99): the goal record -> [goal x, y in the pelvis yaw frame, time left]; the sim encoder
        bias xi[4:33] corrupts the joint positions."""
        return policy_proprio(S, self.jmap.to_isaac(a_prev_mj), self.goal.obs(S, cmd), self.q0_isaac, self.jmap,
                              bias_mj=xi[..., 4 : 4 + NUM_J], noise=noise)

    def joint_target(self, a_mj: torch.Tensor) -> torch.Tensor:
        """Joint position setpoint, the action-convention-free world-model input."""
        return self.default_q + self.action_scale * a_mj

    def advance_cmd(self, cmd, dt: float):
        """The goal record one step later (time elapsed)."""
        return self.goal.advance(cmd, dt)

    def reward(self, S, K, c, a, a_prev, cmd, dt: float, terms: bool = False):
        """Per-step reward (scaled by dt). ``c``: foot contact probabilities (..., 2)."""
        cf = self.cfg
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        fv, rot = K["fv"], K["rot"]
        G = self.goal
        # "walking" until the goal is reached, then a standing command
        e_dir, gdist = G.direction(p, cmd)
        reached = (gdist < G.reach).float().detach()
        nreach = 1 - reached
        speed = nreach * G.speed
        active = (speed > cf.cmd_threshold).float()

        # capped progress along the travel direction (detached), mapped to [0, 1] ((1 + speed along it / goal speed)
        # / 2, clamped; 1 once reached): standing is worth half, walking away 0. Positive like the velocity tracking
        # it replaces (a zero-mean task reward taught the policy to fall early: the shaping penalties then make ending
        # the episode the best return)
        prog = ((e_dir * v[..., :2]).sum(-1) / G.speed).clamp(-1.0, 1.0)
        r_lin = nreach * 0.5 * (1.0 + prog) + reached
        # once reached: stand still (the velocity tracking of a zero command)
        r_ang = reached * (torch.exp(-(v_b[..., :2] ** 2).sum(-1) / cf.std_lin**2)
                           + torch.exp(-(w_b[..., 2] ** 2) / cf.std_ang**2))
        r_near = torch.exp(-((gdist / 0.5) ** 2))  # differentiable through the imagined base position
        hy = torch.atan2(R[..., 1, 0], R[..., 0, 0])
        ty = torch.atan2(e_dir[..., 1], e_dir[..., 0])
        far = nreach * (gdist > 0.5).float()
        r_face = far * 0.5 * (1.0 + torch.cos(ty - hy)) + (1.0 - far)  # 1 facing the way, 0 facing back
        r_over = ((v[..., :2].norm(dim=-1) - (G.speed + 0.3)).clamp(min=0.0) / 0.4).clamp(max=1.0)
        r_task = (cf.w_progress * r_lin + cf.w_goal_still * r_ang + cf.w_goal_near * r_near + cf.w_face * r_face
                  + cf.w_overspeed * r_over)
        r_extra = cf.w_lin_z * v_b[..., 2] ** 2 + cf.w_ang_xy * (w_b[..., :2] ** 2).sum(-1)
        g_torso = -rot[..., 0, 2, :]
        r_up = torch.exp(-(g_torso[..., :2] ** 2).sum(-1) / cf.std_upright**2)
        stand = (speed < cf.walking_threshold).float().unsqueeze(-1)
        run = (speed >= cf.running_threshold).float().unsqueeze(-1)
        std = self.std["std_standing"] * stand + self.std["std_running"] * run + self.std["std_walking"] * (1 - stand - run)
        r_pose = torch.exp(-(((q - self.default_q) / std) ** 2).mean(-1)) * stand.squeeze(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        vxy = fv[..., :2].norm(dim=-1)
        dc = torch.relu(cf.clearance_target - K["clear"])
        r_clear = (dc * vxy).sum(-1) * active
        r_slip = ((fv[..., :2] ** 2).sum(-1) * c).sum(-1) * active
        r_bav = (w[..., :2] ** 2).sum(-1)
        cl, cr = c[..., 0], c[..., 1]
        walking = (speed > 0.2).float()
        r_gait = walking * (cl * (1 - cr) + cr * (1 - cl) - 2 * (1 - cl) * (1 - cr))
        # sole support: unsupported share of each sole in contact
        u = K["unsup"].sum(-1)
        r_foothold = (c * u).sum(-1)
        r_still = stand.squeeze(-1) * (1 - c).sum(-1)
        dev_abs = (q - self.default_q).abs()
        # the gradient of the distance field pushes every body part away from what it is about to hit: per sphere 0
        # (a margin away) to 1 (touching), capped, so a fall onto the ground is not worth more than that
        margin = self.terrain.col_margin
        r_collide = (((margin - K["clr"]) / margin).clamp(0.0, 1.0) * self.terrain.col_weight).sum(-1)
        r_dev = (cf.w_dev_waist * (dev_abs * self.m_waist).sum(-1) + cf.w_dev_hip * (dev_abs * self.m_hip).sum(-1)
                 + cf.w_dev_arms * (dev_abs * self.m_arms).sum(-1))
        r = (r_task + cf.w_upright * r_up + cf.w_pose * r_pose + cf.w_limits * r_lim
             + cf.w_action_rate * r_rate + cf.w_clearance * r_clear + cf.w_slip * r_slip + cf.w_body_ang_vel * r_bav
             + cf.w_gait * r_gait + cf.w_foothold * r_foothold + cf.w_still * r_still
             + cf.w_collide * r_collide + r_dev + r_extra) * dt  # fmt: skip
        if terms:  # lin = progress, ang = standing still at the goal
            return r, {"lin": r_lin, "ang": r_ang, "near": r_near, "face": r_face, "over": r_over, "upright": r_up,
                       "pose": r_pose, "limits": r_lim, "rate": r_rate, "clear": r_clear, "slip": r_slip,
                       "gait": r_gait, "foothold": r_foothold, "dev": r_dev, "still": r_still, "collide": r_collide}
        return r

    def termination(self, S, K) -> torch.Tensor:
        R = S[1]
        out = (R[..., 2, 2] < math.cos(self.cfg.term_angle)) | (K["hb"] < self.cfg.term_height)
        return out | ((K["clr"] + self.terrain.term_offset).amin(-1) < self.cfg.term_clear)

    def soft_termination(self, S, K, tz: float = 0.02, tt: float = 0.03, tc: float = 0.005) -> torch.Tensor:
        R = S[1]
        alive = torch.sigmoid((R[..., 2, 2] - math.cos(self.cfg.term_angle)) / tt) * torch.sigmoid(
            (K["hb"] - self.cfg.term_height) / tz)
        # argmin + gather (compiled amin gave NaN gradients)
        c = K["clr"] + self.terrain.term_offset
        cmin = c.gather(-1, c.detach().argmin(-1, keepdim=True)).squeeze(-1)
        alive = alive * torch.sigmoid((cmin - self.cfg.term_clear) / tc)
        return 1 - alive

    def critic_features(self, S, K, c, cmd, xi_n) -> torch.Tensor:
        p, R = S[0], S[1]
        H = yaw_mat(R)
        feet = (H.transpose(-1, -2).unsqueeze(-3) @ (K["fp"] - p.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1).flatten(-2)
        scan = self.terrain.critic_scan(p, R)
        # the policy's command inputs (goal in the yaw frame, time left)
        return torch.cat((invariant_features(S), K["tf"], c, feet, self.goal.obs(S, cmd), xi_n, scan), -1)
