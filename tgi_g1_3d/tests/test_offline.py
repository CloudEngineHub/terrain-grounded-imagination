"""Simulator-free checks (no Isaac Sim / Kit needed; needs a GPU for Warp):

    python tests/test_offline.py

the terrain generator with the recipe's columns, the goal sites, FK collision spheres vs. MuJoCo, standing on flat
ground, the MDP heads on the overhang tiles (clearance, collision reward gradient, terminations), the LiDAR voxels and
the policy, and the terrain columns of a checkpoint from before this package.
"""

import math
import re
import time
import types

import mujoco
import numpy as np
import torch

from tgi_g1_3d import policy_io
from tgi_g1_3d.constants import G1_MJCF
from tgi_g1_3d.env.env_cfg import isaac_terrains_cfg, parse_cols
from tgi_g1_3d.env.sim import IsaacLocoSim
from tgi_g1_3d.mdp import interface as I
from tgi_g1_3d.mdp.goal import OBS_SIGN, Goal3D
from tgi_g1_3d.mdp.lidar_vox import NX, NY, NZ
from tgi_g1_3d.mdp.mdp import RewardCfg, unflatten_state
from tgi_g1_3d.training.config import TERRAIN_COLS, build_parser

dev = "cuda:0"
torch.manual_seed(0)
np.random.seed(0)
rng = np.random.default_rng(0)

# 0. the recipe's defaults and the terrain columns of a checkpoint from before this package (the recipe run's arguments)
cfg0 = build_parser().parse_args([])
assert cfg0.terrain_cols == TERRAIN_COLS and cfg0.iterations == 40_000 and cfg0.num_envs == 4096
legacy = {"terrain": "default", "cmd3d": "goal", "percept": "lidar", "lidar_vox": 3, "ground": "field", "wm_points": 1,
          "stepping_stones": 0.3, "base_cols": 20, "pit_step": 0.0,
          "extra_cols": "pyramid_stairs:-1,pyramid_stairs_inv:-1,boxes:-1,pit:-1,hf_pyramid_slope:-1,"
                        "hf_pyramid_slope_inv:-1,flat:1,random_rough:2,stepping_stones:2,stepping_stones_flat:2,gaps:5",
          "struct_cols": "lowbar:2,lowceil:2,ledge:2"}
assert policy_io.terrain_cols_of(legacy) == TERRAIN_COLS, policy_io.terrain_cols_of(legacy)
print(f"0. default terrain columns {TERRAIN_COLS} (= the recipe run's terrain options)")

t0 = time.time()
cols = parse_cols(TERRAIN_COLS)
cfg = isaac_terrains_cfg(cols)
cfg.seed = 1
assert cfg.num_cols == sum(cols.values()) and list(cfg.sub_terrains) == list(cols)
gen = cfg.class_type(cfg, device="cpu")
print(f"   terrain built in {time.time() - t0:.1f} s; bounds {gen.terrain_mesh.bounds.round(1).tolist()}")
fams = {}
for (r, c), t in gen.tiles3d.items():
    fams[t.family] = fams.get(t.family, 0) + 1
assert fams == {k: 10 * v for k, v in cols.items() if k in ("lowbar", "lowceil", "ledge")}, fams
low = {f"{t.family}{r}": round(min(b[4] for b in t.structure), 2) for (r, c), t in sorted(gen.tiles3d.items())}
print("   3D tiles by family:", fams, "; lowest overhang by (family, row):", low)

m = mujoco.MjModel.from_xml_path(G1_MJCF)
jn = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
q0 = torch.tensor([next((v for k, v in I.DEFAULT_POSE.items() if re.fullmatch(k, n)), 0.0) for n in jn], device=dev)
sim = types.SimpleNamespace(terrain3d=gen, floor_mesh=gen.floor_mesh, terrain_mesh=gen.terrain_mesh, kin_model=m,
                            joint_names=jn, device=dev, default_q=q0, action_scale=torch.full((29,), 0.25, device=dev),
                            soft_limits=(torch.full((29,), -3.0, device=dev), torch.full((29,), 3.0, device=dev)))
sim.heightmap = types.MethodType(IsaacLocoSim.heightmap, sim)
sim.structure_sdf = types.MethodType(IsaacLocoSim.structure_sdf, sim)
hm = sim.heightmap(dev)
sim.goal = Goal3D(gen, hm, dev, seed=1)
t0 = time.time()
mdp = policy_io.build_mdp(sim, dev, RewardCfg())
print(f"   mdp built in {time.time() - t0:.1f} s; wm_dim {mdp.terrain.wm_dim}, critic_dim {mdp.critic_dim}, "
      f"{mdp.kin.n_col} collision spheres, roles {dict((r, mdp.terrain.col_roles.count(r)) for r in set(mdp.terrain.col_roles))}")
assert mdp.terrain.wm_dim == 1 + 4 * (30 + mdp.kin.n_col)

# 1. goal sites: every tile has valid sites on the ring, none in a gap or a stone pit
G = sim.goal
n_ok = G.site_ok.sum(-1)
h_site = hm.query(G.sites)
print(f"1. goal sites: valid per tile min {int(n_ok.min())} mean {float(n_ok.float().mean()):.1f}; "
      f"site height min {float(h_site[G.site_ok].min()):.3f} m")
assert int(n_ok.min()) > 0 and float(h_site[G.site_ok].min()) > -0.2

# 2. FK collision spheres vs MuJoCo
d = mujoco.MjData(m)
err = 0.0
for _ in range(5):
    d.qpos[:3] = rng.normal(size=3)
    qq = rng.normal(size=4)
    d.qpos[3:7] = qq / np.linalg.norm(qq)
    d.qpos[7:] = rng.uniform(-0.5, 0.5, 29)
    mujoco.mj_forward(m, d)
    S = unflatten_state(torch.tensor(np.concatenate([d.qpos[:7], np.zeros(6), d.qpos[7:], np.zeros(29)]),
                                     dtype=torch.float32, device=dev)[None])
    cp = mdp.kin.forward(*S, collision=True)[4][0].cpu().numpy()
    ref = np.concatenate([d.xpos[b] + offs.cpu().numpy() @ d.xmat[b].reshape(3, 3).T for b, offs in mdp.kin.col])
    err = max(err, np.abs(cp - ref).max())
print(f"2. FK collision spheres vs MuJoCo: max error {err:.1e} m")
assert err < 1e-4

# 3. standing in the middle of a flat tile: supported soles, nothing in contact
prop = np.array(list(cols.values()), float) / cfg.num_cols  # family of each column, as the generator assigns them
col_fam = [list(cols)[int(np.min(np.where(c / cfg.num_cols + 0.001 < np.cumsum(prop))[0]))] for c in range(cfg.num_cols)]
assert col_fam == [f for f, n in cols.items() for _ in range(n)], col_fam
col0 = col_fam.index("flat")
pf = torch.tensor([[gen.corner_xy[0] + 0 * 8 + 4.0, gen.corner_xy[1] + col0 * 8 + 4.0, 0.0]], device=dev)
for dz in (0.0, 0.02, -0.02):
    pf[:, 2] = hm.query(pf[:, :2]) + 0.754 + dz
    sf = torch.cat((pf, torch.tensor([[1.0, 0, 0, 0]], device=dev), torch.zeros(1, 6, device=dev), q0[None],
                    torch.zeros(1, 29, device=dev)), -1)
    Sf = unflatten_state(sf)
    Kf = mdp.context(Sf)
    print(f"3. flat, pelvis {0.754 + dz:.3f} m: sole distance {[round(x, 3) for x in Kf['clear'][0].tolist()]}, unsupported "
          f"share {[round(x, 3) for x in Kf['unsup'][0, :, 0].tolist()]}, min body clearance "
          f"{float((Kf['clr'] + mdp.terrain.term_offset).amin()):.3f} m, terminated {bool(mdp.termination(Sf, Kf))}, "
          f"hb {float(Kf['hb']):.3f}")
    assert not bool(mdp.termination(Sf, Kf))
    if dz > 0:  # (the default pose at 0.754 m sinks the soles ~3 cm into the ground: half supported)
        assert float(Kf["unsup"][0, :, 0].max()) < 0.2

# 4. MDP heads on the overhang tiles: random spots, standing posture
keys = [k for k, tt in gen.tiles3d.items() if tt.has_structure]
B = 512
kk = [keys[i] for i in rng.integers(0, len(keys), B)]
p = torch.tensor([[gen.corner_xy[0] + k[0] * 8 + 4 + rng.uniform(-2.5, 2.5), gen.corner_xy[1] + k[1] * 8 + 4 + rng.uniform(-2.5, 2.5), 0.0]
                  for k in kk], dtype=torch.float32, device=dev)
p[:, 2] = hm.query(p[:, :2]) + 0.76
yaw = torch.rand(B, device=dev) * 2 * math.pi
quat = torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), -1)
s = torch.cat((p, quat, torch.zeros(B, 6, device=dev), q0.expand(B, -1), torch.zeros(B, 29, device=dev)), -1).requires_grad_(True)
S = unflatten_state(s)
K = mdp.context(S)
cmd = torch.stack((p[:, 0] + 3.0, p[:, 1], torch.zeros(B, device=dev), torch.full((B,), 10.0, device=dev)), -1)
a = torch.zeros(B, 29, device=dev)
r, terms = mdp.reward(S, K, torch.ones(B, 2, device=dev), a, a, cmd, 0.02, terms=True)
term, soft = mdp.termination(S, K), mdp.soft_termination(S, K)
gr = torch.autograd.grad(terms["collide"].sum(), s, retain_graph=True)[0]
gn = torch.autograd.grad(terms["near"].sum(), s)[0]
qs = torch.quantile(K["clr"].amin(-1), torch.tensor([0.1, 0.5, 0.9], device=dev)).tolist()
print(f"4. standing at random spots of the overhang tiles: min clearance p10/p50/p90 {qs[0]:.2f}/{qs[1]:.2f}/{qs[2]:.2f} m, "
      f"terminated {term.float().mean():.2f}, collision term > 0 in {(terms['collide'] > 0).float().mean():.2f}, "
      f"its gradient w.r.t. the base position is finite: {bool(torch.isfinite(gr).all())}, nonzero in "
      f"{(gr[:, :3].abs().sum(-1) > 0).float().mean():.2f}; goal-near gradient nonzero in "
      f"{(gn[:, :2].abs().sum(-1) > 0).float().mean():.2f}")
assert torch.isfinite(gr).all() and torch.isfinite(r).all() and torch.isfinite(soft).all()
cf = mdp.critic_features(S, K, torch.ones(B, 2, device=dev), cmd, torch.zeros(B, 9, device=dev))
assert cf.shape[-1] == mdp.critic_dim
ob = G.obs(S, cmd)
assert ob.shape == (B, 3) and torch.allclose(ob[:, 2], torch.full((B,), 10.0, device=dev))

# 5. LiDAR voxels from these states, the policy, the mirror
Sd = unflatten_state(s.detach())
lid = mdp.lidar
st = lid.new_state(B)
grid = lid.cast(K["torso_p"].detach(), K["torso_R"].detach(), K["cp"].detach(), err=st["odom"])
lid.fuse(st, torch.arange(B, device=dev), grid)
vox = lid.observe(st)
occ = lid.unpack(vox)
print(f"5. LiDAR voxels {tuple(vox.shape)} -> occupancy {tuple(occ.shape[1:])}: occupied per robot mean "
      f"{float(occ.sum((1, 2, 3)).mean()):.0f}; slices with returns above the torso (overhangs) in "
      f"{float((occ[:, 24:].sum((1, 2, 3)) > 0).float().mean()):.2f} of the robots")
assert occ.shape[1:] == (NZ, NX, NY) and torch.equal(lid.mirror(lid.mirror(vox)), vox)
pi = policy_io.make_policy(dev)
o = mdp.proprio(Sd, a, cmd, torch.zeros(B, 38, device=dev))
act = pi(o.unsqueeze(1), vox)
assert torch.allclose(I.mirror_proprio(I.mirror_proprio(o, OBS_SIGN), OBS_SIGN), o)
print(f"   policy: {tuple(act.shape)} actions, {sum(x.numel() for x in pi.parameters()) / 1e6:.2f} M parameters")
torch.cuda.synchronize()
t0 = time.time()
for _ in range(20):
    lid.cast(K["torso_p"].detach(), K["torso_R"].detach(), K["cp"].detach(), err=st["odom"])
torch.cuda.synchronize()
t1 = time.time()
for _ in range(20):
    K = mdp.context(Sd)
torch.cuda.synchronize()
print(f"   timing at B = {B}: one scan {(t1 - t0) / 20 * 1e3:.1f} ms, context (FK + 3D field) "
      f"{(time.time() - t1) / 20 * 1e3:.1f} ms; GPU {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
print("all checks passed")
