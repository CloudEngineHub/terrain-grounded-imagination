"""The base G1 env configured for world-model training on Newton: terrains, robot USD and lagged actions
(domain randomization is applied by ``tgi_g1_3d.env.sim``).
"""

from __future__ import annotations

import os

import torch

from ..constants import G1_NEWTON_USD

OVERHANG_FAMILIES = ("lowbar", "lowceil", "ledge")


def parse_cols(spec: str) -> dict[str, int]:
    """'family:columns,...' -> {family: columns}, in the given order (the order of the terrain columns)."""
    return {k: int(v) for k, v in (x.split(":") for x in spec.split(",") if x)}


def isaac_terrains_cfg(terrain_cols: dict[str, int], stone_width=(0.6, 0.45), stone_gap=(0.05, 0.15),
                       stone_prog: float = 1.0, gap_width=(0.1, 0.35)):
    """The training terrain: ``terrain_cols`` columns per family (10 difficulty rows each), in that order.

    Families: stepping_stones (tops +-5 cm at the hardest level) and stepping_stones_flat (level tops) over a pit,
    gaps (flat ground rings and trenches), the overhang tiles lowbar / lowceil / ledge (``overhangs.py``), and any
    sub-terrain of the base env's training terrain by its name (random_rough, flat, pyramid_stairs, boxes, ...).
    """
    from fpm.terrains import TRAINING_TERRAINS_CFG

    from .terrain3d import generator_cls, struct_tile_cfg
    from .terrains import isaac_gaps, isaac_stepping_stones

    cfg = TRAINING_TERRAINS_CFG.copy()
    base = dict(cfg.sub_terrains)
    total = sum(terrain_cols.values())
    st = {"stone_width_range": tuple(stone_width), "stone_distance_range": tuple(stone_gap), "progression": float(stone_prog)}
    subs = {}
    for fam, n in terrain_cols.items():
        if fam == "stepping_stones":
            sub = isaac_stepping_stones(**st)
        elif fam == "stepping_stones_flat":
            sub = isaac_stepping_stones(stone_height_limit=(0.0, 0.0), **st)
        elif fam == "gaps":
            sub = isaac_gaps(gap_width_range=tuple(gap_width))
        elif fam in OVERHANG_FAMILIES:
            sub = struct_tile_cfg(fam, 0.0)
        else:
            assert fam in base, f"unknown terrain family {fam}"
            sub = base[fam]
        sub.proportion = n / total
        subs[fam] = sub
    cfg.sub_terrains = subs
    cfg.num_cols = total
    cfg.class_type = generator_cls()
    return cfg


def make_isaac_env_cfg(num_envs: int, seed: int = 0, terrain_cols: dict[str, int] | None = None, episode_s: float = 20.0,
                       phys: str = "", terrain_opts: dict | None = None):
    from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
    from isaaclab.utils import configclass
    from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

    import fpm.tasks.locomotion.mdp as fmdp
    from fpm.tasks.locomotion.config.g1.env_cfg import FpmEnvCfg

    cfg = FpmEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = episode_s
    cfg.sim.physics = RoughPhysicsCfg().newton_mjwarp
    # --phys: solver / collision budgets (key=value,...); "contacts_per_env" sets rigid_contact_max per robot. The
    # auto-sized buffers (5.9 M collision slots, njmax 1000) cost the simulator ~1.45 GB at 4096 robots for no speed
    # (~60 contacts and <= 289 constraint rows per robot are used)
    for kv in filter(None, phys.split(",")):
        k, v = kv.split("=")
        v = int(v) if v.lstrip("-").isdigit() else float(v)
        if k == "contacts_per_env":
            k, v = "rigid_contact_max", int(v) * num_envs
        ph = cfg.sim.physics
        tgt = ph if k == "num_substeps" else ph.collision_cfg if k in ("rigid_contact_max", "max_triangle_pairs") else ph.solver_cfg
        assert hasattr(tgt, k), k
        setattr(tgt, k, v)
        print(f"physics override: {k} = {v}", flush=True)
    # the base env's G1, with collision on the capsules (scripts/convert_g1_usd.py)
    assert os.path.exists(G1_NEWTON_USD), f"{G1_NEWTON_USD} missing: run scripts/convert_g1_usd.py once (README)"
    cfg.scene.robot = cfg.scene.robot.replace(spawn=cfg.scene.robot.spawn.replace(usd_path=G1_NEWTON_USD))
    cfg.scene.terrain.terrain_generator = isaac_terrains_cfg(terrain_cols, **(terrain_opts or {}))
    cfg.scene.terrain.max_init_terrain_level = None
    # keep the torso height scanner: Newton's contact sensor needs it
    for k in ("terrain_levels", "gravity_offset_level"):
        setattr(cfg.curriculum, k, None)
    for k in ("physics_material", "add_base_mass", "base_com", "default_joint_pos_offset", "actuator_pd_gains",
              "joint_friction", "gravity_assist", "constant_disturbance", "push_robot"):
        setattr(cfg.events, k, None)

    @configclass
    class _Obs:
        @configclass
        class _Policy(ObservationGroupCfg):  # the pipeline builds its own observations from the state
            base_lin_vel = ObservationTermCfg(func=fmdp.base_lin_vel)

        policy: _Policy = _Policy()

    cfg.observations = _Obs()
    cfg.actions.joint_pos = JointPositionActionCfg(class_type=_lagged_action_cls(), asset_name="robot",
                                                   joint_names=[".*"], scale=0.25, use_default_offset=True)
    cfg.terminations.wm_extra = TerminationTermCfg(func=_extra_termination)
    return cfg


def _extra_termination(env) -> torch.Tensor:
    sim = getattr(env, "_loco_sim", None)
    if sim is None or sim.extra_termination is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    from ..mdp.mdp import unflatten_state

    return sim.extra_termination(unflatten_state(sim.flat_state()))


def _lagged_action_cls():
    from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

    class _Lagged(JointPositionAction):
        """Joint targets reach the actuators ``lag`` physics steps late (per env), as mjlab's actuator delay."""

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.lag = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
            self._prev = self._offset.expand(env.num_envs, -1).clone()
            self._k = 0

        def process_actions(self, actions):
            self._prev = self.processed_actions.clone()
            super().process_actions(actions)
            self._k = 0

        def apply_actions(self):
            tgt = torch.where((self._k < self.lag).unsqueeze(-1), self._prev, self.processed_actions)
            self._asset.set_joint_position_target_index(target=tgt, joint_ids=self._joint_ids)
            self._k += 1

        def reset(self, env_ids=None):
            super().reset(env_ids)
            ids = slice(None) if env_ids is None else env_ids
            self._prev[ids] = self._offset.expand(self.num_envs, -1)[ids]
            self._processed_actions[ids] = self._offset.expand(self.num_envs, -1)[ids]

    return _Lagged
