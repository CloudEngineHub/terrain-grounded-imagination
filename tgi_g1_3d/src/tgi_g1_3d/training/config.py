"""Command-line options of ``scripts/train.py``. The defaults are the full recipe.

This module does not import torch or Isaac Lab, so the options are parsed before the simulator starts.
"""

from __future__ import annotations

import argparse
import os
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the project root

TERRAIN_COLS = "random_rough:4,flat:2,stepping_stones:5,stepping_stones_flat:5,gaps:5,lowbar:2,lowceil:2,ledge:2"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Terrain Grounded Imagination: train a 3D G1 locomotion policy through a world model.")

    g = p.add_argument_group("run")
    g.add_argument("--log_dir", type=str, default=None, help="output directory (default: logs/<date_time>)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--iterations", type=int, default=40_000)
    g.add_argument("--resume", type=str, default=None, help="checkpoint (last.pt) to continue from")
    g.add_argument("--max_hours", type=float, default=1e9, help="stop and save after this long (this job's time only)")
    g.add_argument("--ckpt_every", type=int, default=2000)
    g.add_argument("--log_every", type=int, default=50)

    g = p.add_argument_group("simulator and curriculum")
    g.add_argument("--num_envs", type=int, default=4096)
    g.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
    g.add_argument("--buffer_steps", type=int, default=200, help="replay capacity: buffer_steps x num_envs transitions")
    g.add_argument("--warmup_steps", type=int, default=64, help="simulator steps collected before the first update")
    g.add_argument("--action_noise", type=float, default=0.1, help="exploration noise of the simulator actions")
    g.add_argument("--terrain_cols", type=str, default=TERRAIN_COLS,
                   help="terrain columns per family 'family:columns,...' (10 difficulty rows each): stepping_stones "
                        "(tops +-5 cm at the hardest level), stepping_stones_flat, gaps, the overhang tiles lowbar / "
                        "lowceil / ledge, and any family of the base env's training terrain (random_rough, flat, ...)")
    g.add_argument("--stone_width", type=float, nargs=2, default=[0.6, 0.45],
                   help="stepping stones: stone width at level 0 -> hardest (m)")
    g.add_argument("--stone_gap", type=float, nargs=2, default=[0.05, 0.15], help="... gap between stones (m)")
    g.add_argument("--stone_prog", type=float, default=1.0, help="... difficulty progression exponent")
    g.add_argument("--gap_width", type=float, nargs=2, default=[0.1, 0.35],
                   help="gaps: trench width level 0 -> hardest (m), flat ground at the same height on both sides")
    g.add_argument("--sgs_spawns", type=int, default=1, help="curriculum: spawn patches per terrain cell (squared)")
    g.add_argument("--sgs_dirs", type=int, default=1,
                   help="curriculum: direction bins per terrain cell (the side of the episode's first goal)")
    g.add_argument("--sgs_neighbor", type=float, default=0.25,
                   help="curriculum: a configuration's success counts as at least this times that of the same "
                        "configuration one level easier")
    g.add_argument("--sgs_group_adapt", type=float, default=0.25,
                   help="> 0: terrain-type shares adapt to how unsolved each type is (prior x (this floor + need), "
                        "need = mean shortfall of its levels below 0.9 success); 0: fixed shares by column count")
    g.add_argument("--sgs_target", type=float, default=0.8, help="curriculum: success rate the terrain sampler aims for")
    g.add_argument("--sgs_window", type=int, default=16,
                   help="curriculum: outcomes kept per configuration (a configuration is visited about once per 1k iterations)")

    g = p.add_argument_group("goal command")
    g.add_argument("--goal_ring", type=float, nargs=2, default=[2.9, 3.3],
                   help="goal sites: Chebyshev distance from the tile centre (m); the 0.5 m seam band starts at 3.5")
    g.add_argument("--goal_speed", type=float, default=0.6, help="nominal speed toward the goal (progress cap, m/s)")
    g.add_argument("--goal_reach", type=float, default=0.3, help="goal reached within this distance (m)")
    g.add_argument("--goal_hold", type=float, default=1.0, help="stand at a reached goal this long before the next (s)")

    g = p.add_argument_group("world model")
    g.add_argument("--wm_hidden", type=int, nargs="+", default=[1024, 1024, 1024])
    g.add_argument("--wm_window", type=int, default=8, help="autoregressive training window (steps)")
    g.add_argument("--wm_batches", type=int, default=8, help="world-model updates per iteration")
    g.add_argument("--wm_batch", type=int, default=2048)
    g.add_argument("--contact_w", type=float, default=0.5, help="weight of the contact loss")
    g.add_argument("--lr", type=float, default=2e-4, help="learning rate of the world model and the critic")
    g.add_argument("--muon_min_dim", type=int, default=1,
                   help="world model: weight matrices with both sides >= this go to Muon (1: all matrices, also the output layer)")
    g.add_argument("--muon_lr_mult", type=float, default=1.0, help="Muon learning rate = mult x Adam's (RMS-matched)")
    g.add_argument("--contact_roles", type=str, default="brace:allowed,shin:tolerated,thigh:tolerated",
                   help="'name part:role,...' for the body's collision spheres: allowed (no penalty), tolerated (small "
                        "penalty) or forbidden (ends the episode, the default)")
    g.add_argument("--hm_res", type=float, default=0.04, help="resolution of the ground columns of the 3D field (m)")

    g = p.add_argument_group("policy learning in imagination")
    g.add_argument("--horizon", type=int, default=32, help="imagined steps (20 ms each)")
    g.add_argument("--pi_batch", type=int, default=1280, help="imagined rollouts per policy update")
    g.add_argument("--pi_lr", type=float, default=2e-4)
    g.add_argument("--pi_muon_mult", type=float, default=4.0,
                   help="policy Muon step multiple at the start, falling linearly to x1 over --pi_mult_decay")
    g.add_argument("--pi_mult_decay", type=int, default=1700,
                   help="iterations (from the start / resume) over which the policy Muon multiple falls linearly to x1; "
                        "0: constant")
    g.add_argument("--pi_ema", type=float, default=0.995,
                   help="deployed policy = exponential moving average of the trained one with this decay; saved as "
                        "pi_ema, used by evaluation")
    g.add_argument("--vox_lr", type=float, default=1e-3, help="Adam rate of the voxel encoder (constant)")
    g.add_argument("--lr_decay_iters", type=int, default=100_000, help="cosine decay to 0.1 x the learning rates")
    g.add_argument("--gamma", type=float, default=0.99)
    g.add_argument("--lam", type=float, default=0.95, help="lambda of the critic targets")
    g.add_argument("--pg_event", type=float, default=0.3,
                   help="cut the gradient through the model at imagined touchdowns whose unsupported sole share exceeds "
                        "this (bootstrap from the critic there); 0 = plain H-step return + critic bootstrap")
    g.add_argument("--lr_coef", type=float, default=0.1, help="weight of the likelihood-ratio (advantage) term")
    g.add_argument("--imag_noise", type=float, default=0.2, help="action noise in imagination when --lr_coef > 0")
    g.add_argument("--imag_stand", type=float, default=0.1,
                   help="share of imagined rollouts whose goal is where the robot stands")
    g.add_argument("--sym_coef", type=float, default=2.0, help="weight of the left/right mirror-consistency loss")
    g.add_argument("--critic_epochs", type=int, default=5)
    g.add_argument("--critic_minibatches", type=int, default=4)
    g.add_argument("--wm_only_iters", type=int, default=300, help="iterations that train only the world model")

    g = p.add_argument_group("rewards and terminations")
    g.add_argument("--w_progress", type=float, default=3.0,
                   help="(1 + speed along the goal direction / --goal_speed) / 2, clamped to [0, 1]; 1 once reached")
    g.add_argument("--w_goal_near", type=float, default=1.0, help="exp(-(distance / 0.5 m)^2), differentiable")
    g.add_argument("--w_goal_still", type=float, default=1.0,
                   help="once reached, exp(-|v_xy|^2 / 0.25) + exp(-w_z^2 / 0.5) (stand still)")
    g.add_argument("--w_face", type=float, default=1.0,
                   help="(1 + cos(heading - travel direction)) / 2 while more than 0.5 m from the goal, else 1")
    g.add_argument("--w_overspeed", type=float, default=-1.0, help="per 0.4 m/s above --goal_speed + 0.3 (capped at 1)")
    g.add_argument("--w_gait", type=float, default=0.25)
    g.add_argument("--clearance_target", type=float, default=0.1, help="swing-foot clearance target above the terrain (m)")
    g.add_argument("--w_foothold", type=float, default=-3.0, help="contact x unsupported sole share")
    g.add_argument("--w_upright", type=float, default=0.25)
    g.add_argument("--w_pose", type=float, default=2.5, help="at the goal only")
    g.add_argument("--w_still", type=float, default=-1.0, help="at the goal: per foot out of contact")
    g.add_argument("--w_dev_waist", type=float, default=-1.0)
    g.add_argument("--w_dev_hip", type=float, default=-1.0)
    g.add_argument("--w_dev_arms", type=float, default=-0.1)
    g.add_argument("--w_collide", type=float, default=-1.0,
                   help="per collision sphere: relu(margin - clearance) / margin, margin and weight by its role")
    g.add_argument("--term_angle", type=float, default=0.7, help="imagined tilt termination (rad), the base env's limit")

    g = p.add_argument_group("speed")
    g.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"],
                   help="mixed precision; GPUs without native bf16 fall back to fp32")
    g.add_argument("--compile", type=int, default=1, help="torch.compile the update functions")
    g.add_argument("--cudagraphs", type=int, default=1, help="replay the world-model update as CUDA graphs")
    g.add_argument("--cg_imag", type=int, default=1, help="replay the imagination step as CUDA graphs")
    g.add_argument("--async_collect", type=int, default=1,
                   help="run the simulator in a thread, overlapping the updates (it acts with networks one iteration old)")
    g.add_argument("--async_after", type=int, default=700, help="iteration from which the simulator overlaps the updates")
    g.add_argument("--phys", type=str, default="contacts_per_env=100,nconmax=100,njmax=500",
                   help="Newton solver / collision budgets (key=value,...; contacts_per_env -> rigid_contact_max); the "
                        "auto-sized defaults cost ~1.45 GB at 4096 robots. '' keeps Isaac Lab's preset")
    g.add_argument("--vram_gb", type=float, default=13.5,
                   help="GPU memory budget of the whole run (simulator + torch); 13.5 fits a 16 GB GPU")
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cfg = build_parser().parse_args(argv)
    if cfg.log_dir is None:
        cfg.log_dir = os.path.join(REPO, "logs", time.strftime("%Y-%m-%d_%H-%M-%S"))
    cfg.log_dir = os.path.abspath(cfg.log_dir)
    return cfg
