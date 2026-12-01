"""The LiDAR voxels on a known scene, and the fused ray-to-voxel kernel against the torch reference.
Simulator-free (needs a GPU):  python tests/test_lidar_voxels.py

Scene: flat floor (z = 0) and a bar 0.5 m ahead at 1.2-1.3 m height; torso at 0.95 m.
"""
import time

import numpy as np
import torch
import trimesh

from tgi_g1_3d.mdp.lidar_vox import NX, NZ, LidarVoxels

dev = "cuda:0"
V = np.array([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], np.float32)
F = [[0, 1, 2], [0, 2, 3]]
x0, x1, y0, y1, z0, z1 = 0.45, 0.55, -1, 1, 1.2, 1.3
bv = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float32)
bf = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
               [0, 6, 4], [1, 5, 7], [1, 7, 3]]) + 4
mesh = trimesh.Trimesh(np.concatenate((V, bv)), np.concatenate((np.array(F), bf)), process=False)

# 1. one noise-free scan from a torso at 0.95 m: the floor 0.95 m below and the bar 0.25-0.35 m above
g = LidarVoxels(mesh, dev, torch.zeros(1, device=dev) + 0.01)
tp = torch.tensor([[0.0, 0.0, 0.95]], device=dev)
R = torch.eye(3, device=dev)[None]
cp = torch.full((1, 1, 3), 100.0, device=dev)
grid = g.cast(tp, R, cp, noise=False)
occ = g.unpack(grid.float())[0]  # (NZ, NX, NY)
zc = (np.arange(NZ) + 0.5) * 0.05 - 1.0 - 0.2  # torso-frame z of slice centres
xc = (np.arange(NX) + 0.5) * 0.05 - 0.8
print("1. occupied voxels", int(occ.sum()))
slices = np.nonzero(occ.sum((1, 2)).cpu().numpy())[0]
for k in slices:
    xs = np.nonzero(occ[k].sum(1).cpu().numpy())[0]
    print(f"   slice {k:2d} torso z {zc[k]:+.3f} (world {zc[k] + 0.95:+.3f}) voxels {int(occ[k].sum()):4d} x range "
          f"{xc[xs.min()]:+.3f}..{xc[xs.max()]:+.3f}")
world = zc[slices] + 0.95
assert (np.abs(world) < 0.05).any() and ((world > 1.15) & (world < 1.35)).any()
# mirror is an involution
m = g.mirror(grid.float())
assert torch.equal(g.mirror(m), grid.float())
# noisy pass, ring and delay
st = g.new_state(3)
gg = g.cast(tp.repeat(3, 1), R.repeat(3, 1, 1), cp.repeat(3, 1, 1), noise=True, err=st["odom"])
g.fuse(st, torch.arange(3, device=dev), gg)
print("   observe", tuple(g.observe(st).shape), "noisy voxels", int(g.unpack(g.observe(st)).sum() / 3))

# 2. fused kernel vs the torch reference: the same voxels without noise (also with a sensor pose error)
B = 256
torch.manual_seed(0)
tp = torch.zeros(B, 3, device=dev)
tp[:, 2] = 0.8 + 0.3 * torch.rand(B, device=dev)
tp[:, :2] = torch.rand(B, 2, device=dev)
ang = 0.3 * (torch.rand(B, 3, device=dev) - 0.5)


def rot(a):
    cx, sx, cy, sy, cz, sz = a[:, 0].cos(), a[:, 0].sin(), a[:, 1].cos(), a[:, 1].sin(), a[:, 2].cos(), a[:, 2].sin()
    o, z = torch.ones_like(cx), torch.zeros_like(cx)
    Rx = torch.stack((o, z, z, z, cx, -sx, z, sx, cx), -1).view(-1, 3, 3)
    Ry = torch.stack((cy, z, sy, z, o, z, -sy, z, cy), -1).view(-1, 3, 3)
    Rz = torch.stack((cz, -sz, z, sz, cz, z, z, z, o), -1).view(-1, 3, 3)
    return Rz @ Ry @ Rx


R = rot(ang).contiguous()
g = LidarVoxels(mesh, dev, torch.full((53,), 0.05, device=dev))
cp = tp.unsqueeze(1) + 0.4 * (torch.rand(B, 53, 3, device=dev) - 0.5) - torch.tensor([0, 0, 0.3], device=dev)  # body spheres
err = g.sample_odom(B)
g.hit_sigma, g.hole_prob = 0.0, 0.0
for name, e, nz in (("no error", None, False), ("pose error", err, True)):
    A, Bb = g.unpack(g._cast(tp, R, cp, nz, e).float()), g.unpack(g._cast_ref(tp, R, cp, nz, e).float())
    mis = float((A != Bb).float().mean())
    print(f"2. {name}: voxels fused {int(A.sum())} ref {int(Bb.sum())} mismatched {int((A != Bb).sum())} ({mis:.2e})")
    assert mis < 1e-4
g.hit_sigma, g.hole_prob = 0.01, 0.02
a = g.unpack(g._cast(tp, R, cp, True, err).float())
b = g.unpack(g._cast_ref(tp, R, cp, True, err).float())
print(f"   with noise: voxels fused {int(a.sum())} ref {int(b.sum())} (statistics should match)")
assert abs(float(a.sum()) - float(b.sum())) < 0.02 * float(b.sum())


def t(f, n=10):
    f()
    torch.cuda.synchronize()
    s = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.time() - s) / n * 1e3


print(f"   time B={B}: fused {t(lambda: g.cast(tp, R, cp, noise=True, err=err)):.1f} ms, "
      f"ref {t(lambda: g._cast_ref(tp, R, cp, True, err)):.1f} ms")
print("voxel checks passed")
