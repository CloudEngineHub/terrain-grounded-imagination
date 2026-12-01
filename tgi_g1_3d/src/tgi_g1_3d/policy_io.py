"""The MDP from a simulator, closed-loop policy execution in the simulator, and checkpoint loading."""

from __future__ import annotations

import torch

from .mdp import MDP, G1Kinematics, RewardCfg
from .mdp.interface import PROPRIO_DIM
from .world_model import Policy

# columns per family of the base env's training terrain (fpm TRAINING_TERRAINS_CFG proportions), for checkpoints
# that describe their terrain with the earlier options (see terrain_cols_of)
_FPM_PROPORTIONS = {"pyramid_stairs": 0.15, "pyramid_stairs_inv": 0.15, "boxes": 0.15, "random_rough": 0.05,
                    "hf_pyramid_slope": 0.075, "hf_pyramid_slope_inv": 0.05, "flat": 0.025, "stepping_stones": 0.3,
                    "pit": 0.05}


def build_mdp(sim, device: str, reward_cfg: RewardCfg | None = None, hm_res: float = 0.04,
              roles: str = "brace:allowed,shin:tolerated,thigh:tolerated") -> MDP:
    """Floor mesh -> heightmap -> the ground columns of the 3D field; overhangs -> its coarse distance grid; MJCF
    kinematics; the goal command; the LiDAR voxels (ray-cast on everything physics collides with)."""
    from .mdp.field import GeometryField
    from .mdp.lidar_vox import LidarVoxels
    from .mdp.terrain import FieldFeatures

    hm = sim.heightmap(device, res=hm_res)
    lo, hi = sim.soft_limits
    kin = G1Kinematics(sim.kin_model, sim.joint_names, device)
    field = GeometryField(hm.h, (hm.ox, hm.oy), hm.res, sim.structure_sdf(device))
    terrain = FieldFeatures(hm, device, field, kin.col_radius, kin.col_names, roles=roles)
    mdp = MDP(kin, terrain, sim.goal, sim.default_q, sim.joint_names, lo, hi, sim.action_scale, reward_cfg or RewardCfg())
    mdp.lidar = LidarVoxels(sim.terrain_mesh, device, kin.col_radius)
    return mdp


def make_policy(device: str) -> Policy:
    return Policy(PROPRIO_DIM).to(device)


class SimRunner:
    def __init__(self, pi: Policy, mdp: MDP, sim, noise: bool = True):
        self.pi, self.mdp, self.sim, self.noise = pi, mdp, sim, noise
        self.vox = mdp.lidar.new_state(sim.N)

    @torch.no_grad()
    def observe(self):
        """(proprioception (N, 99), LiDAR voxels (N, vox_dim)): a new scan every STEPS_PER_SCAN episode steps."""
        from .mdp.lidar_vox import STEPS_PER_SCAN

        sim, mdp, lid, st = self.sim, self.mdp, self.mdp.lidar, self.vox
        S = sim.state()
        o = mdp.proprio(S, sim.a_prev, sim.command(), sim.xi(), noise=self.noise)
        K = mdp.context(S)
        ep = sim.ep_len.long()
        lid.advance(st, ep == 0, self.noise)
        ids = ((ep % STEPS_PER_SCAN) == 0).nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            grid = lid.cast(K["torso_p"][ids], K["torso_R"][ids], K["cp"][ids], self.noise, err=st["odom"][ids])
            lid.fuse(st, ids, grid)
        return o, lid.observe(st)

    @torch.no_grad()
    def act(self):
        """Returns actions in the simulator's (MJCF) joint order."""
        o, e = self.observe()
        return self.mdp.jmap.to_mj(self.pi(o.unsqueeze(1), e))


def terrain_cols_of(a: dict) -> str:
    """The run's --terrain_cols. Checkpoints of the 3D G1 development code before this package describe the same
    terrain with --stepping_stones, --base_cols, --pit_step, --extra_cols and --struct_cols; this recomputes the
    columns per family from those, as their env_cfg.isaac_terrains_cfg did."""
    if "terrain_cols" in a:
        return a["terrain_cols"]
    assert a.get("terrain", "default") == "default" and a.get("cmd3d") == "goal" and a.get("percept") == "lidar" \
        and int(a.get("lidar_vox", 0)) == 3 and a.get("ground") == "field" and int(a.get("wm_points", 0)) == 1, \
        "not a goal-command 3D G1 checkpoint with LiDAR voxels and the 3D field"
    import numpy as np

    parse = lambda s: {k: int(v) for k, v in (x.split(":") for x in s.split(",") if x)}  # noqa: E731
    num_cols = int(a.get("base_cols", 20))
    pit_step = float(a.get("pit_step", 0.05))
    subs = dict(_FPM_PROPORTIONS, stepping_stones_flat=0.0)
    if pit_step > 0:
        subs["pit_step"] = pit_step
    n_stones = round(float(a.get("stepping_stones", 0.6)) * num_cols)
    num_cols += pit_step > 0
    n_flat = n_stones // 2
    others = [k for k in subs if k not in ("stepping_stones", "stepping_stones_flat")]
    w = np.array([_FPM_PROPORTIONS.get(k, subs[k]) for k in others])
    free = num_cols - n_stones - len(others)
    share = w / w.sum() * free
    cols = 1 + np.floor(share).astype(int)
    for i in np.argsort(-(share - np.floor(share)))[: free - int(np.floor(share).sum())]:
        cols[i] += 1
    n = {k: int(c) for k, c in zip(others, cols)}
    n["stepping_stones"], n["stepping_stones_flat"] = n_stones - n_flat, n_flat
    n = {k: n[k] for k in subs}  # the base env's order, stepping_stones_flat (and pit_step) last
    extra = parse(a.get("extra_cols", ""))
    for k in [k for k, v in extra.items() if v < 0]:
        del n[k]
    for k, v in extra.items():
        if v >= 0:
            n[k] = n.get(k, 0) + v
    n.update(parse(a.get("struct_cols", "")))
    assert "pit_step" not in n, "pit_step columns are not part of this package"
    return ",".join(f"{k}:{v}" for k, v in n.items() if v > 0)


def sim_kwargs(a: dict) -> dict:
    """IsaacLocoSim options of a run, from its arguments (training/config.py; earlier checkpoints: terrain_cols_of)."""
    from .env.env_cfg import parse_cols

    return {"terrain_cols": parse_cols(terrain_cols_of(a)), "sgs_spawns": a["sgs_spawns"], "sgs_dirs": a["sgs_dirs"],
            "phys": a.get("phys", ""), "hm_res": a.get("hm_res", 0.04),
            "terrain_opts": {"stone_width": tuple(a["stone_width"]), "stone_gap": tuple(a["stone_gap"]),
                             "stone_prog": a["stone_prog"], "gap_width": tuple(a["gap_width"])},
            "goal_cfg": {"ring": tuple(a["goal_ring"]), "speed": a["goal_speed"], "reach": a["goal_reach"],
                         "hold": a["goal_hold"], "seed": a["seed"]}}


class Bundle:
    """The deployed policy of a training checkpoint (``ckpt_<it>.pt``): the averaged policy if the run kept one."""

    def __init__(self, ck: dict, device: str):
        self.ck, self.args = ck, ck["args"]
        self.pi = make_policy(device)
        self.pi.load_state_dict(ck.get("pi_ema") or ck["pi"])
        self.pi.eval()
        self.device = device

    def make_runner(self, sim, noise: bool = True) -> SimRunner:
        a = self.args
        mdp = build_mdp(sim, self.device, hm_res=a.get("hm_res", 0.04),
                        roles=a.get("contact_roles", "brace:allowed,shin:tolerated,thigh:tolerated"))
        return SimRunner(self.pi, mdp, sim, noise)


def load_policy_bundle(path: str, device: str) -> Bundle:
    return Bundle(torch.load(path, map_location=device, weights_only=False), device)
