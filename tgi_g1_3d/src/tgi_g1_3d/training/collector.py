"""Simulator collection with the deployable controller (proprioception + LiDAR voxels -> policy).

With ``--async_collect`` the simulator runs in a thread on the default CUDA stream while the updates run on their own
stream; it acts with a copy of the policy that is refreshed every iteration.
"""

from __future__ import annotations

import copy
import threading

import torch

from ..mdp import normalize_xi, unflatten_state
from ..policy_io import SimRunner


class Collector:
    def __init__(self, sim, mdp, pi, wm, buffer, logger, action_noise: float, threaded: bool):
        self.sim, self.mdp, self.pi, self.wm, self.buffer, self.logger = sim, mdp, pi, wm, buffer, logger
        self.action_noise = action_noise
        self.threaded = threaded
        self.steps = 0  # simulator transitions collected (environments x steps)
        if threaded:
            pi_act = copy.deepcopy(pi).requires_grad_(False)
            self._copies = list(zip(pi_act.state_dict().values(), pi.state_dict().values()))
            self.sim_stream = torch.cuda.default_stream()
            self.train_stream = torch.cuda.Stream()
            torch.cuda.synchronize()
            torch.cuda.set_stream(self.train_stream)
            self.runner = SimRunner(pi_act, mdp, sim, noise=True)
        else:
            self.train_stream = None
            self.runner = SimRunner(pi, mdp, sim, noise=True)

    @torch.no_grad()
    def _simulate(self, n_steps: int):
        records = []
        for _ in range(n_steps):
            o, vox = self.runner.observe()
            a = self.mdp.jmap.to_mj(self.runner.pi(o.unsqueeze(1), vox))
            a = torch.clamp(a + self.action_noise * torch.randn_like(a), -10, 10)
            records.append((o, self.sim.step(a)))  # (the voxels are cast again from the replayed states)
        return records, self.sim.env.scene.terrain.terrain_levels.float().mean()

    def _simulate_job(self, n_steps: int, job: dict):
        with torch.cuda.stream(self.sim_stream):
            job["result"] = self._simulate(n_steps)
            job["done"] = torch.cuda.Event()
            job["done"].record(self.sim_stream)

    def start(self, n_steps: int, overlap: bool = False) -> dict:
        """Simulate n_steps; with overlap (threaded mode only), in a thread that ``finish`` joins."""
        job = {}
        if not self.threaded:
            job["result"] = self._simulate(n_steps)
            return job
        with torch.no_grad():  # refresh the simulator's copies of the networks on the update stream
            torch._foreach_copy_([d for d, _ in self._copies], [s for _, s in self._copies])
        self.sim_stream.wait_stream(self.train_stream)
        if overlap:
            job["thread"] = threading.Thread(target=self._simulate_job, args=(n_steps, job), daemon=True)
            job["thread"].start()
        else:
            self._simulate_job(n_steps, job)
        return job

    @torch.no_grad()
    def finish(self, job: dict):
        if "thread" in job:
            job["thread"].join()
        if "result" not in job:
            raise RuntimeError("the simulator thread failed (see its traceback above)")
        if self.threaded:
            self.train_stream.wait_event(job["done"])
        records, level = job["result"]
        mdp, wm = self.mdp, self.wm
        # frozen normalizers (count reached max_count, ~20k iterations at 4096 envs) skip their inputs entirely: the
        # world-model terrain features of every new transition cost ~45 ms per iteration (one host sync per finish)
        live = [n.count < n.max_count for n in (wm.in_norm, wm.out_norm, self.pi.obs_norm)]
        live = [bool(x) for x in torch.stack(live).tolist()]
        for o, out in records:
            if live[2]:
                self.pi.obs_norm.update(o)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            self.buffer.add(out)
            if live[0]:
                wm.in_norm.update(wm.inputs(S0, mdp.wm_terrain(S0), mdp.joint_target(out["a"]),
                                            mdp.joint_target(out["a_prev"]), normalize_xi(out["xi"])))
            if live[1]:
                wm.out_norm.update(wm.targets(S0, S1))
            self.steps += self.sim.N
            self.logger.add_transition(out, S1, self.sim.dt)
        self.logger.add_level(level)

    def collect(self, n_steps: int):
        self.finish(self.start(n_steps))
