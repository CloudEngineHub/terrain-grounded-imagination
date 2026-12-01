"""Evaluate a checkpoint in the training simulator, per terrain family and level.

The simulator is built as the trainer builds it (the run's terrain columns, stone and gap ranges and goal command),
without pushes, and the episodes are spread uniformly over the configurations of the chosen levels. Success = the
curriculum's criterion: survived the episode (1000 steps) and reached its first goal in the time allotted.

    python scripts/eval.py --ckpt logs/<run>/ckpt_040000.pt [--num_envs 1024] [--steps 2100] [--levels 0 9]

Reported per family: success; falls (terminated without touching anything); contact (terminated with a forbidden body
part within 1 cm of the terrain); ducked (share of episodes whose lowest head height under an overhang was below
1.2 m). Writes a json next to the checkpoint (or --out).
"""

import argparse
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--num_envs", type=int, default=1024)
p.add_argument("--steps", type=int, default=2100, help="simulator steps (episodes last 1000)")
p.add_argument("--levels", type=int, nargs=2, default=[0, 9], help="first and last terrain level (row)")
p.add_argument("--seed", type=int, default=123)
p.add_argument("--families", nargs="+", default=None, help="only these terrain families")
p.add_argument("--out", type=str, default=None)
p.add_argument("--record", type=int, default=0,
               help="also save the first episode of this many envs (pelvis pose and joints per step, npz)")
args = p.parse_args()

import torch  # noqa: E402

from tgi_g1_3d.env.sim import IsaacLocoSim  # noqa: E402
from tgi_g1_3d.mdp.mdp import unflatten_state  # noqa: E402
from tgi_g1_3d.policy_io import load_policy_bundle, sim_kwargs, terrain_cols_of  # noqa: E402

dev = "cuda:0"
bundle = load_policy_bundle(args.ckpt, dev)
a = bundle.args
if "terrain_cols" not in a:
    print(f"checkpoint from before tgi_g1_3d: terrain columns {terrain_cols_of(a)}", flush=True)
sim = IsaacLocoSim(args.num_envs, dev, seed=args.seed, play=True, **sim_kwargs(a))
runner = bundle.make_runner(sim, noise=True)
mdp = runner.mdp
term_clear = mdp.cfg.term_clear
sim.extra_termination = lambda S: mdp.min_clearance(S) < term_clear

# uniform over the configurations of the chosen levels
imp = sim.env.scene.terrain
rows, cols = imp.terrain_origins.shape[:2]
k = sim.sgs_spawns * sim.sgs_dirs
ids = torch.arange(rows * cols * k, device=dev)
allowed = ids[((ids // (cols * k)) >= args.levels[0]) & ((ids // (cols * k)) <= args.levels[1])]
names = list(sim.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
if args.families:
    keep = torch.tensor([names[int(t)] in args.families for t in sim.col_type], device=dev)
    allowed = allowed[keep[(allowed // k) % cols]]
sim._sgs.sample = lambda n: allowed[torch.randint(0, len(allowed), (n,), device=dev)]
results = []  # (config id, success)
record = sim._sgs.record
sim._sgs.record = lambda c, s: (results.append((c.clone(), s.clone())), record(c, s))[1]
sim.env.reset()
results.clear()

head = mdp.kin.col_names.index("head")
ep = {"type": [], "level": [], "term": [], "contact": [], "struct": [], "len": []}
low_head = torch.full((args.num_envs,), 9.0, device=dev)  # lowest head height above the floor while under structure
duck_log = []
R = min(args.record, args.num_envs)
rec, rec_end = [], torch.full((R,), -1, dtype=torch.long, device=dev)  # states of the first episode, its last step
rec_cfg = sim.cfg_id[:R].clone()
rec_term = torch.zeros(R, dtype=torch.bool, device=dev)

with torch.no_grad():
    for step in range(args.steps):
        if R and step < 1000:
            x = sim.flat_state()[:R]  # p (3), quat (4), v (3), w (3), q (29), qd (29)
            rec.append(torch.cat((x[:, :7], x[:, 13:42]), -1).cpu())
        o, vox = runner.observe()
        act = mdp.jmap.to_mj(bundle.pi(o.unsqueeze(1), vox))
        # head height above the floor where there is an overhang within 0.6 m above the head
        S = sim.state()
        K = mdp.context(S)
        hp = K["cp"][:, head]
        above = mdp.terrain.sdf.query(hp + torch.tensor([0.0, 0.0, 0.35], device=dev)) < 0.25
        hh = hp[:, 2] + 0.06 - mdp.terrain.hm.query(hp[:, :2])
        low_head = torch.where(above, torch.minimum(low_head, hh), low_head)
        out = sim.step(act)
        if "ep_ids" in out:
            i = out["ep_ids"]
            ep["type"].append(out["ep_type"]), ep["level"].append(out["ep_level"]), ep["len"].append(out["ep_len"])
            ep["term"].append(out["term"][i])
            if R:
                j = i[(i < R)]
                j = j[rec_end[j] < 0]
                rec_end[j], rec_term[j] = step, out["term"][j]
            clr = mdp.min_clearance(unflatten_state(out["s1"][i]))
            ep["contact"].append(out["term"][i] & (clr < term_clear + 0.01))
            ep["struct"].append(out["ep_struct"])
            duck_log.append(low_head[i].clone())
            low_head[i] = 9.0

cat = lambda xs: torch.cat(xs) if xs else torch.zeros(0, device=dev)  # noqa: E731
ty, lv, term, contact, struct = (cat(ep[x]) for x in ("type", "level", "term", "contact", "struct"))
# success is taken from the curriculum's own records (config id -> terrain column), independent of episode order
succ, succ_ty = cat([s.float() for _, s in results]), sim.col_type[(cat([c for c, _ in results]).long() // k) % cols]
n_ep = len(ty)
duck = cat(duck_log) if duck_log else torch.full((n_ep,), 9.0, device=dev)
table = {}
print(f"\n{args.ckpt}: {n_ep} episodes, levels {args.levels[0]}-{args.levels[1]}, success {float(succ.mean()):.4f}")
print(f"{'family':24s} {'n':>5s} {'success':>8s} {'falls':>7s} {'contact':>8s} {'ducked<1.2m':>12s}")
for t in sorted(set(ty.long().tolist())):
    m = ty.long() == t
    n = int(m.sum())
    fall = (term[m] & ~contact[m].bool()).float().mean()
    ducked = (duck[m] < 1.2).float().mean()
    row = {"n": n, "success": float(succ[succ_ty == t].mean()), "falls": float(fall), "contact": float(contact[m].float().mean()),
           "ducked": float(ducked), "structure_share": float(struct[m].float().mean())}
    table[names[t]] = row
    print(f"{names[t]:24s} {n:5d} {row['success']:8.3f} {row['falls']:7.3f} {row['contact']:8.3f} {row['ducked']:12.3f}")
m3 = struct.bool()
if m3.any():
    print(f"{'-- with structure':24s} {int(m3.sum()):5d} {'':8s} "
          f"{float((term[m3] & ~contact[m3].bool()).float().mean()):7.3f} {float(contact[m3].float().mean()):8.3f}")
    print(f"{'-- without structure':24s} {int((~m3).sum()):5d} {'':8s} {float(term[~m3].float().mean()):7.3f}")
# success per level band (the curriculum's records: config id -> row = level)
cid = cat([c for c, _ in results]).long()
succ_lv = (cid // k) // cols
bands = [(0, 2), (3, 5), (6, 9)]
print(f"\n{'success by level':24s} " + " ".join(f"{f'L{a_}-{b_}':>9s}" for a_, b_ in bands))
for t in sorted(set(ty.long().tolist())):
    cells = []
    for a_, b_ in bands:
        mm = (succ_ty == t) & (succ_lv >= a_) & (succ_lv <= b_)
        cells.append((float(succ[mm].mean()), int(mm.sum())) if mm.any() else (float("nan"), 0))
    table[names[t]]["by_level"] = {f"L{a_}-{b_}": c_ for (a_, b_), c_ in zip(bands, cells)}
    print(f"{names[t]:24s} " + " ".join(f"{s:5.2f}({n:3d})" if n else f"{'-':>9s}" for s, n in cells))
out_path = args.out or os.path.join(os.path.dirname(args.ckpt), f"eval_{os.path.basename(args.ckpt)[:-3]}"
                                    f"_L{args.levels[0]}-{args.levels[1]}.json")
json.dump({"ckpt": args.ckpt, "episodes": n_ep, "levels": args.levels, "success": float(succ.mean()),
           "families": table}, open(out_path, "w"), indent=2)
print("saved", out_path, flush=True)
if R:
    import numpy as np

    c = (rec_cfg // k).cpu()
    rp = out_path[:-5] + "_rec.npz"
    np.savez_compressed(rp, S=torch.stack(rec).numpy(), end=rec_end.cpu().numpy(), term=rec_term.cpu().numpy(),
                        level=(c // cols).numpy(), family=np.array([names[int(t)] for t in sim.col_type[(c % cols).to(dev)]]),
                        seed=args.seed)  # S: pelvis position, quaternion wxyz, 29 joints (MJCF order)
    print("saved", rp, flush=True)
os._exit(0)
