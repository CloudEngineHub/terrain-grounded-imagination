"""The single 3D field (fine ground columns + coarse overhang grid) against exact distances to an overhang tile's
mesh, on the three overhang families. Simulator-free (needs Isaac Lab's height-field helper and a GPU):

    python tests/test_field.py
"""
import numpy as np
import torch
import trimesh
import warp as wp
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh

from tgi_g1_3d.env import overhangs
from tgi_g1_3d.mdp.field import GeometryField
from tgi_g1_3d.mdp.heightmap import HeightMap
from tgi_g1_3d.mdp.sdf import StructureSDF

dev = "cuda:0"
rng = np.random.default_rng(0)


@wp.kernel
def closest(mesh: wp.uint64, p: wp.array(dtype=wp.vec3), out: wp.array(dtype=float), nrm: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_point(mesh, p[i], 2.0)
    c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    out[i] = q.sign * wp.length(p[i] - c)
    nrm[i] = wp.normalize(p[i] - c) * q.sign


for fam, d in (("lowbar", 0.3), ("lowbar", 0.9), ("lowceil", 0.6), ("ledge", 0.8)):
    b = overhangs.build(fam, d, 11)
    gmesh = overhangs.floor_mesh(convert_height_field_to_mesh)
    omesh = overhangs.structure_mesh(b)
    full = trimesh.util.concatenate([gmesh, omesh])
    hm = HeightMap.from_trimesh(gmesh, dev, res=0.04)
    g = torch.from_numpy(overhangs.structure_sdf(b.structure)).to(dev)[None]
    coarse = StructureSDF(g, torch.zeros(1, 1, dtype=torch.long, device=dev), (0.0, 0.0), 8.0, overhangs.SDF_RES,
                          overhangs.SDF_Z0, overhangs.SDF_CLIP)
    field = GeometryField(hm.h, (hm.ox, hm.oy), hm.res, coarse)
    # sample points near surfaces: within 12 cm above the ground, and around the overhangs
    n = 40000
    xy = rng.uniform(0.7, 7.3, (n, 2))
    top = hm.query_nearest(torch.tensor(xy, dtype=torch.float32, device=dev)).cpu().numpy()
    pts = np.concatenate([xy, (top + rng.uniform(0.0, 0.12, n))[:, None]], 1)
    ob = np.array(b.structure)[rng.integers(0, len(b.structure), n // 2)]
    c = np.stack([rng.uniform(ob[:, 0] - 0.1, ob[:, 1] + 0.1), rng.uniform(ob[:, 2] - 0.1, ob[:, 3] + 0.1),
                  rng.uniform(ob[:, 4] - 0.12, ob[:, 5] + 0.12)], 1)
    pts = np.concatenate([pts, c[(c[:, 0] > 0.6) & (c[:, 0] < 7.4) & (c[:, 1] > 0.6) & (c[:, 1] < 7.4)]])
    x = torch.tensor(pts, dtype=torch.float32, device=dev, requires_grad=True)
    dq, nq = field.query(x, normal=True)
    grad = torch.autograd.grad(dq.sum(), x)[0]
    wm = wp.Mesh(points=wp.array(np.asarray(full.vertices, np.float32), dtype=wp.vec3, device=dev),
                 indices=wp.array(np.asarray(full.faces, np.int32).flatten(), dtype=wp.int32, device=dev))
    ref, rn = torch.zeros(len(pts), device=dev), torch.zeros(len(pts), 3, device=dev)
    wp.launch(closest, dim=len(pts), inputs=[wm.id, wp.from_torch(x.detach().contiguous(), dtype=wp.vec3)],
              outputs=[wp.from_torch(ref), wp.from_torch(rn, dtype=wp.vec3)], device=dev)
    m = (ref > 0.0) & (ref < 0.10)  # outside, within reach of the column window
    e = (dq.detach() - ref).abs()[m]
    cosn = (nq * rn).sum(-1)[m]
    cosg = (torch.nn.functional.normalize(grad, dim=-1) * rn).sum(-1)[m]
    lowest = min(bx[4] for bx in b.structure)
    print(f"{fam:8s} d={d} {len(b.structure):3d} overhang boxes, lowest {lowest:.2f} m: |err| mean {e.mean() * 100:.2f} cm, "
          f"p95 {e.quantile(0.95) * 100:.2f}, p99 {e.quantile(0.99) * 100:.2f}; normal agrees (cos > 0.9) "
          f"{float((cosn > 0.9).float().mean()):.3f}, gradient {float((cosg > 0.9).float().mean()):.3f}")
    assert float(e.mean()) < 0.01 and float((cosg > 0.9).float().mean()) > 0.9
    assert abs(lowest - overhangs.duck_height(d)) < 0.1
print("field checks passed")
