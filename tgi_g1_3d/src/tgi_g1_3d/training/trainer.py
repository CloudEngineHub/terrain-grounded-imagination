"""Terrain Grounded Imagination training loop.

Each iteration collects simulator steps and fits the world model (3D terrain features from the field at every step),
then backpropagates the return of ``horizon`` imagined steps through the world model into the policy, with a critic
bootstrap and the gradient cut at imagined touchdowns on unsupported terrain. In imagination the policy sees the goal
relative to the imagined pose and LiDAR voxels ray-cast from the imagined states.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import Counter

import torch
import torch.nn as nn

from ..env.env_cfg import parse_cols
from ..env.sim import IsaacLocoSim
from ..mdp import RewardCfg, normalize_xi, unflatten_state
from ..mdp.goal import OBS_SIGN
from ..mdp.interface import mirror_joints, mirror_proprio
from ..mdp.lidar_vox import HISTORY, STEPS_PER_SCAN
from ..policy_io import build_mdp, make_policy, sim_kwargs
from ..world_model import Critic, ReplayBuffer, WorldModel, networks
from .collector import Collector
from .logger import TrainLogger
from .optim import cosine_lr, load_optimizer_state, make_optimizer, set_lr, skip_if_nonfinite

# floor of the per-dimension error scale: position, rotation, velocity, angular velocity, q, qd
ERR_FLOOR = (3e-3,) * 3 + (5e-3,) * 3 + (2e-2,) * 3 + (5e-2,) * 3 + (3e-3,) * 29 + (5e-2,) * 29


class Profiler:
    """Per-phase wall time in ms per iteration (``TGI_PROF=1``); syncs only the update stream."""

    def __init__(self, stream: torch.cuda.Stream | None):
        self.enabled = os.environ.get("TGI_PROF") == "1"
        self.stream, self.acc, self.t = stream, {}, time.perf_counter()

    def tick(self, name: str):
        if not self.enabled:
            return
        self.stream.synchronize() if self.stream is not None else torch.cuda.synchronize()
        t = time.perf_counter()
        self.acc[name] = self.acc.get(name, 0.0) + t - self.t
        self.t = t

    def report(self, iters: int):
        if self.enabled:
            total = sum(self.acc.values())
            print("   prof ms/it: " + " ".join(f"{k}={1e3 * v / iters:.1f}" for k, v in self.acc.items())
                  + f" total={1e3 * total / iters:.1f}", flush=True)
            self.acc.clear()


def requires_grad(*modules: nn.Module | None, flag: bool):
    for m in modules:
        if m is not None:
            m.requires_grad_(flag)


class Trainer:
    def __init__(self, cfg: argparse.Namespace):
        self.cfg = cfg
        self.dev = dev = "cuda:0"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(cfg.seed)
        if cfg.amp == "bf16" and torch.cuda.get_device_capability()[0] < 8:
            print("no native bf16 on this GPU (compiled bf16 graphs would fall back to eager): --amp none", flush=True)
            cfg.amp = "none"
        networks.AMP_DTYPE = torch.bfloat16 if cfg.amp == "bf16" else None
        os.makedirs(cfg.log_dir, exist_ok=True)
        json.dump(vars(cfg), open(os.path.join(cfg.log_dir, "args.json"), "w"), indent=2)

        # simulator first; torch gets the rest of --vram_gb
        free0, total = torch.cuda.mem_get_info()
        self.sim = sim = IsaacLocoSim(cfg.num_envs, dev, seed=cfg.seed, sgs_window=cfg.sgs_window,
                                      sgs_neighbor=cfg.sgs_neighbor, sgs_target=cfg.sgs_target,
                                      sgs_group_adapt=cfg.sgs_group_adapt, **sim_kwargs(vars(cfg)))
        sim_gb = (free0 - torch.cuda.mem_get_info()[0]) / 1e9
        torch_gb = cfg.vram_gb - sim_gb
        assert torch_gb > 1.0, f"--vram_gb {cfg.vram_gb} is too small: the simulator alone uses {sim_gb:.2f} GB"
        torch.cuda.set_per_process_memory_fraction(min(torch_gb * 1e9 / total, 1.0))
        print(f"VRAM budget {cfg.vram_gb:.1f} GB: simulator {sim_gb:.2f} GB, torch cap {torch_gb:.2f} GB", flush=True)

        reward_cfg = RewardCfg(w_gait=cfg.w_gait, clearance_target=cfg.clearance_target, w_foothold=cfg.w_foothold,
                               w_dev_waist=cfg.w_dev_waist, w_dev_hip=cfg.w_dev_hip, w_dev_arms=cfg.w_dev_arms,
                               w_upright=cfg.w_upright, w_pose=cfg.w_pose, w_still=cfg.w_still,
                               term_angle=cfg.term_angle, w_collide=cfg.w_collide, w_progress=cfg.w_progress,
                               w_goal_near=cfg.w_goal_near, w_goal_still=cfg.w_goal_still, w_face=cfg.w_face,
                               w_overspeed=cfg.w_overspeed)
        self.mdp = mdp = build_mdp(sim, dev, reward_cfg, hm_res=cfg.hm_res, roles=cfg.contact_roles)
        print(f"terrain columns {parse_cols(cfg.terrain_cols)}; 3D contact world model: {mdp.kin.n_col} collision spheres "
              f"{dict(Counter(mdp.terrain.col_roles))}, terrain input {mdp.terrain.wm_dim - 1} values", flush=True)

        # the same structure-contact termination in the simulator as in imagination; compiled (no CUDA graphs: it runs
        # in the collection thread)
        def extra_termination(S):
            return mdp.min_clearance(S) < mdp.cfg.term_clear

        sim.extra_termination = torch.compile(extra_termination) if cfg.compile else extra_termination

        self.wm = WorldModel(mdp.terrain.wm_dim, tuple(cfg.wm_hidden)).to(dev)
        # contact-point input: the model does not see the pelvis height (the first terrain feature)
        keep = torch.ones(mdp.terrain.wm_dim, device=dev)
        keep[0] = 0.0
        wm_in = self.wm.inputs
        self.wm.inputs = lambda S, tf, a, a_prev, xi_n: wm_in(S, tf * keep, a, a_prev, xi_n)
        self.pi = make_policy(dev)  # base env observation layout, Isaac joint order
        self.critic = Critic(mdp.critic_dim).to(dev)
        self.opt_wm = make_optimizer("muon", self.wm, cfg.lr, muon_lr_mult=cfg.muon_lr_mult, muon_min_dim=cfg.muon_min_dim)
        # the policy MLP on Muon (matrices with both sides >= 128), the voxel encoder on its own Adam at a fixed rate
        self.pi_mult0 = cfg.pi_muon_mult
        self.pi_params = list(self.pi.net.parameters())
        self.opt_pi = make_optimizer("muon", nn.ModuleList([self.pi.net]), cfg.pi_lr, betas=(0.9, 0.95),
                                     muon_lr_mult=self.pi_mult0, muon_min_dim=128)
        self.vox_params = list(self.pi.cloud.parameters())
        self.opt_vox = torch.optim.Adam(self.vox_params, lr=cfg.vox_lr, fused=True)
        # the deployed policy: an average of the trained one's iterates (not trained itself)
        self.pi_ema = copy.deepcopy(self.pi).requires_grad_(False)
        self.opt_v = make_optimizer("adam", self.critic, cfg.lr)
        for name, opt in (("world model", self.opt_wm), ("policy", self.opt_pi)):
            print(f"{name} optimizer: {opt.describe()}", flush=True)

        self.start_it, self.wall_offset, sim_steps = 0, 0.0, 0
        self.mult_start = 0  # the large-step schedule counts from here
        if cfg.resume:
            self.start_it, self.wall_offset, sim_steps = self._load(cfg.resume)
            # resuming a run trained with the same schedule continues it; otherwise (a fine-tune) it starts now
            same = cfg.pi_mult_decay > 0 and self._resume_args.get("pi_mult_decay") == cfg.pi_mult_decay
            self.mult_start = 0 if same else self.start_it
        self.t_start = time.time() - self.wall_offset
        self.err_floor = torch.tensor(ERR_FLOOR, device=dev)
        self._compile()

        self.buffer = ReplayBuffer(cfg.buffer_steps, cfg.num_envs, dev)
        names = list(sim.cfg.scene.terrain.terrain_generator.sub_terrains.keys())
        self.logger = TrainLogger(cfg.log_dir, resume=self.start_it > 0, log_every=cfg.log_every, terrain_names=names,
                                  device=dev)
        self.collector = Collector(sim, mdp, self.pi, self.wm, self.buffer, self.logger, cfg.action_noise,
                                   threaded=bool(cfg.async_collect))
        self.collector.steps = sim_steps
        self.prof = Profiler(self.collector.train_stream)
        # overlap only once the CUDA graphs are recorded
        self.overlap_from = max(cfg.async_after, cfg.wm_only_iters + 50, self.start_it + 50)
        if cfg.async_collect:
            print(f"async collection: the simulator overlaps the updates from iteration "
                  f"{max(self.overlap_from, self.start_it)}", flush=True)
        self.last_sym_loss = torch.zeros((), device=dev)
        self.last_event_share = torch.zeros((), device=dev)

    def _load(self, path: str) -> tuple[int, float, int]:
        ck = torch.load(path, map_location=self.dev)
        self._resume_args = ck.get("args", {})
        self.wm.load_state_dict(ck["wm"])
        self.pi.load_state_dict(ck["pi"])
        self.critic.load_state_dict(ck["critic"])
        self.pi_ema.load_state_dict(ck.get("pi_ema") or ck["pi"])  # continue the average if the checkpoint has one
        if "opt_vox" in ck:
            self.opt_vox.load_state_dict(ck["opt_vox"])
        for key, opt in (("opt_wm", self.opt_wm), ("opt_pi", self.opt_pi), ("opt_v", self.opt_v)):
            if key in ck and not load_optimizer_state(opt, ck[key], self.dev):
                print(f"resume: {key} optimizer type changed, starting it fresh", flush=True)
        return ck["iteration"], ck["wall_time"], ck["sim_steps"]

    def save(self, it: int):
        for b_ema, b in zip(self.pi_ema.buffers(), self.pi.buffers()):  # observation norms: data statistics
            b_ema.copy_(b)
        ck = {"wm": self.wm.state_dict(), "pi": self.pi.state_dict(), "pi_ema": self.pi_ema.state_dict(),
              "critic": self.critic.state_dict(), "opt_wm": self.opt_wm.state_dict(), "opt_pi": self.opt_pi.state_dict(),
              "opt_vox": self.opt_vox.state_dict(), "opt_v": self.opt_v.state_dict(), "iteration": it,
              "wall_time": time.time() - self.t_start, "sim_steps": self.collector.steps, "args": vars(self.cfg),
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        last = os.path.join(self.cfg.log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        keep = ("pi", "pi_ema", "wm", "critic", "iteration", "wall_time", "sim_steps", "args", "saved_at")
        torch.save({k: ck[k] for k in keep}, os.path.join(self.cfg.log_dir, f"ckpt_{it:06d}.pt"))  # without optimizers

    def _compile(self):
        """The per-step functions, as closures (torch.compile; CUDA graphs for the world-model loss and imagination)."""
        cfg, mdp, wm, pi, dt = self.cfg, self.mdp, self.wm, self.pi, self.sim.dt
        err_floor, jmap = self.err_floor, mdp.jmap

        def wm_loss(s, a, a_prev, xi, s1, c1, mask):
            S = unflatten_state(s[:, 0])
            preds, logits = [], []
            for j in range(cfg.wm_window):
                S, lg = wm.step(S, mdp.wm_terrain(S), mdp.joint_target(a[:, j]), mdp.joint_target(a_prev[:, j]),
                                normalize_xi(xi[:, j]))
                preds.append(S), logits.append(lg)
            S_hat = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))
            logits = torch.stack(logits, 1)
            std = torch.maximum(wm.out_norm.std(), err_floor)
            e = ((wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2).mean(-1)
            bce = nn.functional.binary_cross_entropy_with_logits(logits, c1, reduction="none").mean(-1)
            B = s1.shape[0]
            l_dyn, l_c = (e * mask).sum() / B, (bce * mask).sum() / B
            acc = ((((logits > 0).float() == c1).float().mean(-1)) * mask).sum() / mask.sum()
            return l_dyn + cfg.contact_w * l_c, l_dyn, e[:, -1], acc

        def imag_step(S, K, o, vox, a_prev, cmd, xi, xi_n, eps):
            mu = pi(o.unsqueeze(1), vox)  # Isaac joint order
            a_i = mu + eps  # reparameterized exploration noise (zero without the likelihood-ratio term)
            a = jmap.to_mj(a_i)
            S1, lg = wm.step(S, K["tf"], mdp.joint_target(a), mdp.joint_target(a_prev), xi_n)
            K1 = mdp.context(S1)
            # the goal relative to the imagined pose, the time left one step later; the voxels are cast from S1
            # outside this (compiled) step
            o1 = mdp.proprio(S1, a, mdp.advance_cmd(cmd, dt), xi)
            logp = -((a_i.detach() - mu) ** 2).sum(-1) / (2 * cfg.imag_noise**2)
            return S1, K1, torch.sigmoid(lg), a, o1, logp

        def reward(S, K, c, a, a_prev, cmd):
            return mdp.reward(S, K, c, a, a_prev, cmd, dt), mdp.soft_termination(S, K)

        def critic_input(S, c, cmd, xi_n, K=None):
            return mdp.critic_features(S, mdp.context(S) if K is None else K, c, cmd, xi_n)

        def compiled(f, graphs: bool):
            if not cfg.compile:
                return f
            return torch.compile(f, mode="reduce-overhead") if graphs else torch.compile(f)

        self.wm_graphs = bool(cfg.compile and cfg.cudagraphs)
        self.imag_graphs = bool(self.wm_graphs and cfg.cg_imag)
        self.wm_loss = compiled(wm_loss, self.wm_graphs)
        self.imag_step = compiled(imag_step, self.imag_graphs)
        self.reward = compiled(reward, False)
        self.critic_input = compiled(critic_input, False)

    def wm_update(self):
        cfg = self.cfg
        w = self.buffer.sample_windows(cfg.wm_batch, cfg.wm_window, keys=("s", "s1", "a", "a_prev", "xi", "c1", "done"))
        if self.wm_graphs:
            torch.compiler.cudagraph_mark_step_begin()
        loss, l_dyn, e_last, acc = self.wm_loss(w["s"], w["a"], w["a_prev"], w["xi"], w["s1"], w["c1"], w["mask"])
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        self.opt_wm.step()
        m = w["mask"][:, -1]
        # new tensors: CUDA-graph outputs are overwritten by the next replay
        return l_dyn.detach() / cfg.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1), acc.detach().clone()

    def policy_update(self):
        cfg, mdp, dev, pi, critic = self.cfg, self.mdp, self.dev, self.pi, self.critic
        B, H, gamma = cfg.pi_batch, cfg.horizon, cfg.gamma
        lid = mdp.lidar
        if self.imag_graphs:
            torch.compiler.cudagraph_mark_step_begin()

        # starts with the remembered scans' states still in the buffer, grouped by scan phase
        spf, L = STEPS_PER_SCAN, HISTORY
        s, h, (age, env, ep_step) = self.buffer.sample_starts(B, 2, min_age=max(spf * L + spf - 1, 2), index=True)
        ph = ep_step % spf
        order = torch.argsort(ph)
        s, h = {k: v[order] for k, v in s.items()}, {k: v[order] for k, v in h.items()}
        age, env, ep_step, ph = age[order], env[order], ep_step[order], ph[order]
        bounds = torch.searchsorted(ph, torch.arange(spf + 1, device=dev)).tolist()
        S = unflatten_state(s["s"])
        xi, cmd, a_prev = s["xi"], s["cmd"], s["a_prev"]
        if cfg.imag_stand > 0:  # standing = a goal where the robot stands
            cmd = torch.where(torch.rand(B, 1, device=dev) < cfg.imag_stand, mdp.goal.stand(cmd, S[0]), cmd)
        xi_n = normalize_xi(xi)
        K = mdp.context(S)
        with torch.no_grad():
            o = mdp.proprio(S, a_prev, cmd, xi)
            c0 = h["c1"][:, -2]
            # the scans before the start (oldest first; the last one at the start's scan phase), cast from the
            # replayed states of the same episode (invalid where there are none)
            off = spf * (torch.arange(L + 1, device=dev) - L).unsqueeze(0) - ph.unsqueeze(-1)  # (B, L + 1) <= 0
            s_back, ok = self.buffer.states_back(age.unsqueeze(-1), env.unsqueeze(-1), off)
            Sa = unflatten_state(s_back)
            _, _, rot_a, bpos_a, cp_a = mdp._fk(Sa)
            est = lid.new_state(B)

            def cast_hist(b_, k_):
                return lid.cast(bpos_a[b_, k_, 0], rot_a[b_, k_, 0], cp_a[b_, k_], err=est["odom"][b_])

            lid.rebuild(est, ok, cast_hist, chunk=2048)

            def vox_obs():
                out = lid.observe(est)
                return out if networks.AMP_DTYPE is None else out.to(networks.AMP_DTYPE)

            vox = vox_obs()
        requires_grad(self.wm, critic, flag=False)
        S0, K0 = S, K
        Ss, Ks, Cs, As, Aps, Lps = [], [], [], [], [], []
        cmd0, Cmds = cmd, []
        n_sym = max(1, min(B, 4096 // H))  # observations kept per step for the mirror loss
        i0 = torch.randint(0, B, (n_sym,), device=dev)
        Os, Es = [o.detach()[i0]], [vox.detach()[i0]]
        use_lr = cfg.lr_coef > 0
        self.prof.tick("pi_setup")
        for t in range(H):
            Aps.append(a_prev)
            eps = cfg.imag_noise * torch.randn(B, 29, device=dev) if use_lr else torch.zeros(B, 29, device=dev)
            S, K, c, a_prev, o, logp = self.imag_step(S, K, o, vox, a_prev, cmd, xi, xi_n, eps)
            cmd = mdp.advance_cmd(cmd, self.sim.dt)  # the goal record of the new state (time elapsed)
            Cmds.append(cmd)
            Ss.append(S), Ks.append(K), Cs.append(c), As.append(a_prev), Lps.append(logp)
            if t < H - 1:
                with torch.no_grad():  # the scan of the rollouts whose scan phase is due at this step
                    g = (-(t + 1)) % spf
                    lo, hi = bounds[g], bounds[g + 1]
                    if hi > lo:
                        grid = lid.cast(K["torso_p"][lo:hi].detach(), K["torso_R"][lo:hi].detach(),
                                        K["cp"][lo:hi].detach(), err=est["odom"][lo:hi])
                        lid.fuse(est, torch.arange(lo, hi, device=dev), grid)
                    vox = vox_obs()
                i0 = torch.randint(0, B, (n_sym,), device=dev)
                Os.append(o.detach()[i0]), Es.append(vox.detach()[i0])
        self.prof.tick("pi_imag_fwd")

        # rewards and soft terminations of all imagined steps at once
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        K_all = {k: flat([Kt[k] for Kt in Ks]) for k in Ks[0]}
        cmd_all = flat(Cmds)
        r, d = self.reward(S_all, K_all, flat(Cs), flat(As), flat(Aps), cmd_all)
        r, d = r.view(H, B), d.view(H, B)
        alive = torch.cumprod(1 - d, 0)
        c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
        surv = alive[-1]
        r_mean = (c_t * r).detach().sum(0) / H / self.sim.dt
        rews, dones = r.detach(), d.detach()

        # policy objective, differentiable through the world model
        if cfg.pg_event > 0:
            # G_t = r_t + gamma (1 - d_t) ((1 - l_t) V(s_t+1) + l_t G_t+1); l_t = 1 except at cut touchdowns (0)
            xi_all = xi_n.unsqueeze(0).expand(H, -1, -1).flatten(0, 1)
            Vg = critic(self.critic_input(S_all, flat(Cs), cmd_all, xi_all, K_all)).view(H, B)
            with torch.no_grad():  # cut the gradient through the model where it is least reliable
                Ct = torch.stack(Cs)
                touchdown = Ct * (1 - torch.cat((c0.unsqueeze(0), Ct[:-1]), 0))  # soft, (H, B, 2)
                unsupported = torch.stack([Kt["unsup"] for Kt in Ks])[..., 0]  # unsupported sole share
                event = (touchdown * unsupported).amax(-1) > cfg.pg_event
                lam = torch.where(event, torch.zeros(H, B, device=dev), torch.ones(H, B, device=dev))
            self.last_event_share = event.float().mean()
            G = r[-1] + gamma * (1 - d[-1]) * Vg[-1]
            for t in range(H - 2, -1, -1):
                G = r[t] + gamma * (1 - d[t]) * ((1 - lam[t]) * Vg[t] + lam[t] * G)
            J = G
        else:  # H-step return + critic bootstrap
            disc = gamma ** torch.arange(H, device=dev, dtype=torch.float32).unsqueeze(-1)
            J = (disc * c_t * r).sum(0) + gamma**H * surv * critic(self.critic_input(S, Cs[-1], cmd, xi_n))

        # critic values and lambda-return targets of the imagined transitions
        with torch.no_grad():
            stack0 = lambda x0, xs: torch.cat((x0.unsqueeze(0), torch.stack(xs)), 0).flatten(0, 1)  # noqa: E731
            S_c = tuple(stack0(S0[i], [St[i].detach() for St in Ss]) for i in range(6))
            c_c = stack0(c0, [c.detach() for c in Cs])
            cmd_c = stack0(cmd0, Cmds)
            xi_c = xi_n.unsqueeze(0).expand(H + 1, -1, -1).flatten(0, 1)
            K_c = {k: stack0(K0[k].detach(), [Kt[k].detach() for Kt in Ks]) for k in ("tf", "fp")}
            X = self.critic_input(S_c, c_c, cmd_c, xi_c, K_c).view(H + 1, B, -1)
            V = critic(X)
            R = V[-1]
            targets = []
            for t in range(H - 1, -1, -1):
                R = rews[t] + gamma * (1 - dones[t]) * ((1 - cfg.lam) * V[t + 1] + cfg.lam * R)
                targets.append(R)
            targets = torch.stack(targets[::-1])

        loss = -J.mean()
        if use_lr:  # likelihood-ratio term: credit actions by their lambda-return advantage
            adv = targets - V[:-1]
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            loss = loss - cfg.lr_coef * (c_t.detach() * torch.stack(Lps) * adv).mean()
        if cfg.sym_coef > 0:  # mirror consistency: pi(mirror(o)) = mirror(pi(o))
            Of, Ef = torch.cat(Os), torch.cat(Es)
            idx = torch.randint(0, Of.shape[0], (min(4096, Of.shape[0]),), device=dev)
            Of, Ef = Of[idx], Ef[idx]
            a_o = pi(Of.unsqueeze(1), Ef)
            a_m = pi(mirror_proprio(Of, cmd_sign=OBS_SIGN).unsqueeze(1), lid.mirror(Ef))
            sym_loss = ((a_m - mirror_joints(a_o)) ** 2).mean()
            loss = loss + cfg.sym_coef * sym_loss
            self.last_sym_loss = sym_loss.detach()
        self.prof.tick("pi_return_sym")
        self.opt_pi.zero_grad(set_to_none=True)
        self.opt_vox.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.pi_params, 1.0)
        skip_if_nonfinite(self.opt_pi, gn)
        self.opt_pi.step()
        skip_if_nonfinite(self.opt_vox, nn.utils.clip_grad_norm_(self.vox_params, 1.0))
        self.opt_vox.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.pi_ema.parameters()), list(pi.parameters()), 1.0 - cfg.pi_ema)
        requires_grad(self.wm, critic, flag=True)
        self.prof.tick("pi_backward_step")

        critic.norm.update(X)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // cfg.critic_minibatches
        v_loss = torch.zeros((), device=dev)
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(cfg.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = ((critic(Xf[idx]) - Yf[idx]) ** 2).mean()
                self.opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                self.opt_v.step()
        self.prof.tick("critic")
        return loss.detach(), v_loss.detach(), r_mean.mean(), gn.detach(), surv.mean().detach()

    def run(self):
        cfg, collector, logger = self.cfg, self.collector, self.logger
        collector.collect(max(cfg.warmup_steps, cfg.wm_window + 1))
        self.t_start = time.time() - self.wall_offset  # training time, without the setup
        t_job = logger.t_log = time.time()
        step_acc = 0.0
        for it in range(self.start_it, cfg.iterations):
            set_lr(self.opt_wm, cosine_lr(cfg.lr, it, cfg.lr_decay_iters))
            if cfg.pi_mult_decay > 0:  # large Muon steps first, then x1
                u = min(1.0, (it - self.mult_start) / cfg.pi_mult_decay)
                self.opt_pi.muon_lr_mult = self.pi_mult0 + (1.0 - self.pi_mult0) * u
            set_lr(self.opt_pi, cosine_lr(cfg.pi_lr, it, cfg.lr_decay_iters))
            set_lr(self.opt_v, cosine_lr(cfg.lr, it, cfg.lr_decay_iters))
            step_acc += 1.0 / cfg.utd
            n_steps = int(step_acc)
            step_acc -= n_steps
            self.prof.tick("other")

            # in threaded mode the new transitions reach the buffer after this iteration's updates
            job = collector.start(n_steps, overlap=collector.threaded and it >= self.overlap_from)
            if not collector.threaded:
                collector.finish(job)
            self.prof.tick("collect")
            for _ in range(cfg.wm_batches):
                wm_stats = self.wm_update()
            logger.add_wm(*wm_stats)  # the last update of the iteration
            self.prof.tick("wm")
            if it >= cfg.wm_only_iters:
                logger.add_policy(*self.policy_update())
            if collector.threaded:
                collector.finish(job)
                self.prof.tick("collect_wait")

            if (it + 1) % cfg.log_every == 0:
                extra = {}
                if cfg.sym_coef > 0:
                    extra["sym_loss"] = float(self.last_sym_loss)
                if cfg.pg_event > 0:
                    extra["pg_event steps"] = float(self.last_event_share)
                extra.update(self.sim.goal_stats())
                logger.write(it + 1, (time.time() - self.t_start) / 3600, collector.steps,
                             cosine_lr(cfg.pi_lr, it, cfg.lr_decay_iters), extra, sim=self.sim)
                self.prof.report(cfg.log_every)
            if (it + 1) % cfg.ckpt_every == 0 or it + 1 == cfg.iterations:
                self.save(it + 1)
            if (time.time() - t_job) / 3600 > cfg.max_hours:
                self.save(it + 1)
                break
