"""Minimal but correct PPO for the residual policy.

Four design points matter more than the hyper-parameters:

**Entity-level batching.** Buildings have different V and K, so a step's action
vector has a different length in every worker. Rather than padding to a fixed
layout, the nets run on *entities*: zone rows from all workers and all timesteps
go through the same zone net in one batch, and their log-probs are summed back per
env-step with ``index_add``. That is what makes one set of weights valid across
buildings of any size.

**Zero-init residual is verified, not assumed.** ``verify_zero_residual`` checks
that an untrained *deterministic* policy reproduces the rule base action exactly
(continuous and on/off), so a training run cannot start worse than the base
because of initialisation noise.

**Truncation bootstraps, termination does not.** A 5-day slice ends on a time
limit, which is a truncation: the value of the terminal observation must be added
or the last advantage of every episode is biased.

**Rewards are rescaled per slice.** Episode returns on the shipped slices span
roughly -60 to -700 because a severe climate makes every step more expensive. One
value function cannot fit both ends, so an EMA of |reward| per slice normalises
every step before GAE. The scaling is monotone per slice, so it changes what the
critic fits, not what the policy prefers.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.features import RunningNorm
from tools.paths import TRAIN_DATA
from tools.residual_policy import (
    DISCRETE_DELTA_SCALE,
    ResidualNets,
    ResidualPolicy,
    base_action_from,
    bernoulli_entropy_elem,
    bernoulli_logp_elem,
    gaussian_logp,
)
from tools.subproc_env import (
    SampledEnvs,
    SubprocEnvs,
    load_slices,
    select_stratified_slices,
)


# --------------------------------------------------------------------------- #
@dataclass
class Step:
    fz: np.ndarray
    fa: np.ndarray
    fp: np.ndarray
    summ: np.ndarray
    uz: np.ndarray
    ua: np.ndarray
    up: np.ndarray
    pa: np.ndarray          # prior logit per AHU  (K,)
    da: np.ndarray          # sampled on/off per AHU (K,)
    pp: float               # prior logit for the pump
    dp: float               # sampled pump on/off
    logp: float
    value: float
    reward: float           # scaled, used for GAE
    raw_reward: float       # for reporting only
    terminated: bool
    truncated: bool
    final_value: float
    adv: float = 0.0
    ret: float = 0.0
    next_summ: np.ndarray | None = None   # target for the experiment-C head
    pred_valid: bool = True               # False when next_summ is unavailable
    zone_temp: np.ndarray | None = None   # native Kelvin zone temps
    z_act: np.ndarray | None = None       # per-zone [damper, reheat, ahu_t_sp]
    next_zone_dt: np.ndarray | None = None


@dataclass
class Config:
    workers: int = 8
    rollout_steps: int = 256
    epochs: int = 4
    minibatch: int = 128
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    entropy_coef: float = 1e-3
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    seed: int = 0
    refresh_every: int = 10
    #: rule base the residual starts from: pid_water | boost_cold | smart_rule | ...
    base_policy: str = "pid_water"
    #: experiment A -- freeze supply-air and supply-water temperature residuals
    mask_rule_channels: bool = False
    #: experiment B -- "free" (damper+reheat) or "band" (one band offset per zone)
    zone_mode: str = "free"
    #: experiment C -- weight of the auxiliary next-summary prediction loss
    pred_coef: float = 0.0
    #: action-conditioned zone dT auxiliary prediction loss weight
    zone_dyn_coef: float = 0.0
    #: enable online Welford RunningNorm on entity features
    use_obs_norm: bool = False
    #: 2-stage curriculum: freeze discrete residuals for the first 40% of steps
    curriculum: bool = False
    #: freeze discrete residuals permanently (keep base on/off)
    freeze_discrete: bool = False
    #: LR schedule: "constant" | "cosine"
    lr_schedule: str = "constant"
    lr_min_frac: float = 0.1
    #: freeze RunningNorm after this fraction of target steps (0 = never freeze)
    obs_norm_freeze_frac: float = 0.0
    #: online rolling procedural building randomization (Option B)
    rolling_proc: bool = False
    rolling_proc_frac: float = 0.75
    proc_start_seed: int = 2000
    # evaluation
    eval_every: int = 0          # 0 disables the holdout probe
    eval_slices: int = 2
    eval_split: str = "holdout_building"
    eval_max_steps: int = 1440
    # periodic checkpointing (essential on a time-limited host)
    save_every: int = 0          # rounds between checkpoints; 0 disables
    save_path: str = ""


# --------------------------------------------------------------------------- #
class RewardScaler:
    """Normalises per-step rewards so a typical *return* is O(1).

    Dividing by the EMA of |reward| alone leaves returns of order
    ``1/(1-gamma)`` ~ 200, which makes the critic's targets enormous and its loss
    dominate the shared optimiser. Dividing by ``ema/(1-gamma)`` instead means a
    constant-reward trajectory has a return near 1, which is what the value head
    is sized for.
    """

    def __init__(self, gamma: float = 0.995, decay: float = 0.98,
                 floor: float = 0.02) -> None:
        self.gamma = gamma
        self.decay = decay
        self.floor = floor
        self.ema: dict[str, float] = {}

    def update(self, label: str, raw_reward: float) -> None:
        a = abs(float(raw_reward))
        prev = self.ema.get(label)
        self.ema[label] = a if prev is None else self.decay * prev + (1 - self.decay) * a

    def scale(self, label: str) -> float:
        ema = max(self.ema.get(label, 1.0), self.floor)
        return ema / max(1.0 - self.gamma, 1e-6)


# --------------------------------------------------------------------------- #
def verify_zero_residual(trainer: "PPOTrainer", n_steps: int = 3) -> dict[str, float]:
    """An untrained deterministic policy must reproduce the rule base exactly.

    The rule base is stateful (PID integrals), and ``pol.act`` and
    ``base_action_from`` each step it once. Both are therefore started from a
    freshly reset base, so the comparison is between identical states and the
    check leaves no integral wound up for the first real training step.
    """
    obs = trainer.envs.last_obs
    worst_c = worst_d = 0.0
    for w, pol in enumerate(trainer.policies):
        pol.deterministic = True
        for _ in range(n_steps):
            pol.reset()
            a_res, _ = pol.act(obs[w])
            pol.reset()
            a_base = base_action_from(pol.base, obs[w])
            worst_c = max(worst_c, float(np.max(np.abs(
                a_res["continuous_action"] - a_base["continuous_action"]))))
            worst_d = max(worst_d, float(np.max(np.abs(
                a_res["discrete_action"].astype(float)
                - a_base["discrete_action"].astype(float)))))
        pol.reset()
        pol.deterministic = False
    return {"max_abs_diff_continuous": worst_c, "max_abs_diff_discrete": worst_d}


class PPOTrainer:
    def __init__(self, cfg: Config, pool: list[Path] | None = None,
                 split: str = "train") -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.pool = pool if pool is not None else load_slices(split)
        self.nets: ResidualNets | None = None
        self.opt: torch.optim.Optimizer | None = None
        self.envs: SampledEnvs | None = None
        self.policies: list[ResidualPolicy] = []
        self.meta: list[dict] = []
        self.rounds = 0
        self.log: list[dict] = []
        self.eval_log: list[dict] = []
        self.scaler = RewardScaler(gamma=cfg.gamma)
        self._total_env_steps = 0
        self._target_total_steps = 0
        self._base_returns: dict[str, float] = {}
        self._eval_pool: list[Path] | None = None
        self.obs_norm: RunningNorm | None = None
        self._best_eval_delta: float = float("-inf")
        self._proc_seed: int = int(cfg.proc_start_seed)
        self._proc_batch: int = 0
        self._orig_rng = random.Random(cfg.seed + 31337)

    # -- helpers ------------------------------------------------------------ #
    def _make_nets(self, meta: dict) -> ResidualNets:
        fs = ResidualPolicy(meta, None, None).fs  # type: ignore[arg-type]
        if self.cfg.use_obs_norm and self.obs_norm is None:
            self.obs_norm = RunningNorm({
                "zone": fs.zone_dim,
                "ahu": fs.ahu_dim,
                "plant": fs.plant_dim,
                "summary": fs.summary_dim,
            })
        nets = ResidualNets(fs.zone_dim, fs.ahu_dim, fs.plant_dim,
                            fs.summary_dim, hidden=self.cfg.hidden,
                            predict_summary=self.cfg.pred_coef > 0.0,
                            predict_zone_dynamics=self.cfg.zone_dyn_coef > 0.0)
        nets.train()
        return nets

    def _new_policies(self, metas: list[dict], deterministic: bool = False):
        from tools.rules import make_base

        return [ResidualPolicy(m, self.nets,
                               make_base(self.cfg.base_policy, m),
                               deterministic=deterministic,
                               mask_rule_channels=self.cfg.mask_rule_channels,
                               zone_mode=self.cfg.zone_mode,
                               obs_norm=self.obs_norm,
                               freeze_discrete=self.cfg.freeze_discrete) for m in metas]

    def build_pool(self) -> None:
        """Build the worker pool, or refresh it onto a NEW sample of slices.

        A refresh must go through ``SampledEnvs.refresh()``: constructing a new
        ``SampledEnvs`` with ``seed=cfg.seed`` re-seeds its RNG, which draws the
        very same slices every time -- the rest of the pool is never trained on.
        ``refresh()`` keeps the advancing RNG and the episode history.
        """
        if self.cfg.rolling_proc:
            from tools.make_scenarios import generate_rolling_batch

            if self.envs is not None:
                self.envs.close()
            n_proc = max(1, min(self.cfg.workers, int(round(self.cfg.workers * self.cfg.rolling_proc_frac))))
            n_orig = self.cfg.workers - n_proc
            batch_dir = TRAIN_DATA / "_rolling_proc" / f"batch_{self._proc_batch % 2}"
            proc_gins, next_seed = generate_rolling_batch(
                n_proc,
                self._proc_seed,
                batch_dir,
                days=5,
                rng_seed=self.cfg.seed * 1009 + self._proc_batch,
            )
            self._proc_seed = next_seed
            self._proc_batch += 1
            orig_gins = (
                self._orig_rng.sample(self.pool, k=min(n_orig, len(self.pool)))
                if n_orig > 0 and self.pool else []
            )
            picks = proc_gins + orig_gins
            print(
                f"[rolling_proc] batch {self._proc_batch}: {len(proc_gins)} new procedural "
                f"+ {len(orig_gins)} train slices (next_seed={self._proc_seed})",
                flush=True,
            )
            if self.envs is None:
                self.envs = SampledEnvs(picks, workers=len(picks), seed=self.cfg.seed)
            else:
                self.envs.refresh(new_slices=picks)
        else:
            if self.envs is None:
                self.envs = SampledEnvs(self.pool, workers=self.cfg.workers,
                                        seed=self.cfg.seed)
            else:
                self.envs.refresh()
        self.meta = self.envs.envs.metadata()
        if self.nets is None:
            self.nets = self._make_nets(self.meta[0])
            self.opt = torch.optim.Adam(self.nets.parameters(), lr=self.cfg.lr)
        self.policies = self._new_policies(self.meta)
        self.envs.reset()

        per_slice = self.cfg.refresh_every * self.cfg.rollout_steps
        if per_slice < 2160:
            print(f"warning: refresh_every({self.cfg.refresh_every}) x "
                  f"rollout({self.cfg.rollout_steps}) = {per_slice} steps per slice, "
                  f"less than 1.5 x a 1440-step episode. Raise one of them.")

    def close(self) -> None:
        if self.envs is not None:
            self.envs.close()

    # -- rollout ------------------------------------------------------------ #
    @torch.no_grad()
    def collect(self) -> list[list[Step]]:
        assert self.envs is not None and self.nets is not None
        cfg = self.cfg
        trajs: list[list[Step]] = [[] for _ in range(cfg.workers)]
        obs = self.envs.last_obs
        labels = list(self.envs.envs.labels)
        k_ahus = [p.fs.n_ahus for p in self.policies]
        freeze_disc = self._freeze_discrete()
        upd_norm = self._should_update_obs_norm()

        for _ in range(cfg.rollout_steps):
            actions, caches = [], []
            for pol, o in zip(self.policies, obs):
                a, c = pol.act(o, update_norm=upd_norm, freeze_discrete=freeze_disc)
                actions.append(a)
                caches.append(c)
            results = self.envs.step(actions)

            for w, r in enumerate(results):
                c = caches[w]
                raw = float(r["reward"])
                self.scaler.update(labels[w], raw)
                scaled = raw / self.scaler.scale(labels[w])

                k = k_ahus[w]
                done = bool(r["terminated"] or r["truncated"])
                final_value = 0.0
                if (r["truncated"] and not r["terminated"]
                        and r["final_obs"] is not None):
                    final_value = self._value_of(self.policies[w], r["final_obs"])
                step = Step(
                    fz=c["feat"]["zone"], fa=c["feat"]["ahu"],
                    fp=c["feat"]["plant"], summ=c["feat"]["summary"],
                    uz=c["uz"], ua=c["ua"], up=c["up"],
                    pa=c["prior_a"].astype(np.float64),
                    da=c["discrete"][:k].astype(np.float64),
                    pp=float(c["prior_p"]),
                    dp=float(c["discrete"][k]),
                    logp=c["logp"], value=c["value"],
                    reward=scaled, raw_reward=raw,
                    terminated=bool(r["terminated"]),
                    truncated=bool(r["truncated"]),
                    final_value=final_value,
                    zone_temp=c["zone_temp"],
                    z_act=c["z_act"],
                )
                if (cfg.pred_coef > 0.0 or cfg.zone_dyn_coef > 0.0) and done:
                    # The worker has already auto-reset, so r["obs"] belongs to
                    # the NEXT episode. The true successor of this step is the
                    # pre-reset observation; without it the target would cross
                    # the episode boundary.
                    if r["final_obs"] is not None:
                        if cfg.pred_coef > 0.0:
                            step.next_summ = self.policies[w].features(
                                r["final_obs"], update_state=False, update_norm=False)["summary"]
                        if cfg.zone_dyn_coef > 0.0:
                            nxt_t = self.policies[w].fs.zone_band(r["final_obs"])["temp"]
                            step.next_zone_dt = np.clip(nxt_t - c["zone_temp"], -2.0, 2.0).astype(np.float32)
                        step.pred_valid = True
                    else:
                        step.pred_valid = False
                trajs[w].append(step)
                if done:
                    # New episode: the stateful rule base (PID integrals) must
                    # not carry the previous episode's state across the reset.
                    self.policies[w].reset()
                obs[w] = r["obs"]

        # Experiment C / zone dynamics: fill next-state targets within episode.
        if cfg.pred_coef > 0.0 or cfg.zone_dyn_coef > 0.0:
            for w in range(cfg.workers):
                tr = trajs[w]
                for t in range(len(tr)):
                    if not tr[t].pred_valid:
                        continue
                    if cfg.pred_coef > 0.0 and tr[t].next_summ is None:
                        if t + 1 < len(tr):
                            tr[t].next_summ = tr[t + 1].summ
                        else:
                            tr[t].next_summ = self.policies[w].features(
                                obs[w], update_state=False, update_norm=False)["summary"]
                    if cfg.zone_dyn_coef > 0.0 and tr[t].next_zone_dt is None:
                        if t + 1 < len(tr):
                            nxt_t = tr[t + 1].zone_temp
                        else:
                            nxt_t = self.policies[w].fs.zone_band(obs[w])["temp"]
                        if nxt_t is not None and tr[t].zone_temp is not None:
                            tr[t].next_zone_dt = np.clip(nxt_t - tr[t].zone_temp, -2.0, 2.0).astype(np.float32)

        # Window end: bootstrap from the observation it produced.
        for w in range(cfg.workers):
            last = trajs[w][-1]
            if not (last.terminated or last.truncated):
                last.final_value = self._value_of(self.policies[w], obs[w])
                last.truncated = True

        self.envs.envs.last_obs = obs
        self._total_env_steps += cfg.rollout_steps * cfg.workers
        return trajs

    def _freeze_discrete(self) -> bool:
        return bool(
            self.cfg.freeze_discrete
            or (
                self.cfg.curriculum
                and self._target_total_steps > 0
                and self._total_env_steps < int(0.4 * self._target_total_steps)
            )
        )

    def _should_update_obs_norm(self) -> bool:
        if not self.cfg.use_obs_norm:
            return False
        if (
            self.cfg.obs_norm_freeze_frac > 0.0
            and self._target_total_steps > 0
            and self._total_env_steps >= int(self.cfg.obs_norm_freeze_frac * self._target_total_steps)
        ):
            return False
        return True

    def _current_lr(self) -> float:
        if self.cfg.lr_schedule == "cosine" and self._target_total_steps > 0:
            prog = min(max(self._total_env_steps / self._target_total_steps, 0.0), 1.0)
            scale = self.cfg.lr_min_frac + 0.5 * (1.0 - self.cfg.lr_min_frac) * (1.0 + math.cos(math.pi * prog))
            return float(self.cfg.lr * scale)
        return float(self.cfg.lr)

    def _apply_lr(self) -> float:
        lr = self._current_lr()
        if self.opt is not None:
            for pg in self.opt.param_groups:
                pg["lr"] = lr
        return lr

    @torch.no_grad()
    def _value_of(self, pol: ResidualPolicy, obs) -> float:
        s = torch.as_tensor(
            pol.features(obs, update_state=False, update_norm=False)["summary"],
            dtype=torch.float32,
        )[None, :]
        return float(self.nets.value_of(s).reshape(-1)[0])

    # -- advantages --------------------------------------------------------- #
    def add_gae(self, trajs: list[list[Step]]) -> list[Step]:
        cfg = self.cfg
        flat: list[Step] = []
        for traj in trajs:
            gae = 0.0
            for t in reversed(range(len(traj))):
                s = traj[t]
                if s.terminated or s.truncated:
                    gae = 0.0                      # episode boundary
                if s.terminated:
                    next_v = 0.0
                elif s.truncated:
                    next_v = s.final_value          # time limit / window end
                elif t + 1 < len(traj):
                    next_v = traj[t + 1].value
                else:
                    next_v = s.value
                delta = s.reward + cfg.gamma * next_v - s.value
                gae = delta + cfg.gamma * cfg.gae_lambda * gae
                s.adv = gae
                s.ret = gae + s.value
                flat.append(s)
        return flat

    # -- update ------------------------------------------------------------- #
    def update(self, samples: list[Step]) -> dict[str, float]:
        cfg = self.cfg
        nets, opt = self.nets, self.opt
        assert nets is not None and opt is not None

        def cat(attr, dtype=torch.float32):
            return torch.as_tensor(np.concatenate([getattr(s, attr) for s in samples]),
                                   dtype=dtype)

        Z, A, P = cat("fz"), cat("fa"), cat("fp")
        UZ, UA, UP = cat("uz"), cat("ua"), cat("up")
        PA, DA = cat("pa"), cat("da")
        PP = torch.tensor([s.pp for s in samples], dtype=torch.float32)
        DP = torch.tensor([s.dp for s in samples], dtype=torch.float32)
        SUMM = torch.as_tensor(np.stack([s.summ for s in samples]), dtype=torch.float32)

        n = len(samples)
        zn = np.array([s.fz.shape[0] for s in samples])
        an = np.array([s.fa.shape[0] for s in samples])
        pn = np.array([s.fp.shape[0] for s in samples])
        z_off = np.concatenate([[0], np.cumsum(zn)])
        a_off = np.concatenate([[0], np.cumsum(an)])
        p_off = np.concatenate([[0], np.cumsum(pn)])

        old_logp = torch.tensor([s.logp for s in samples], dtype=torch.float32)
        adv = torch.tensor([s.adv for s in samples], dtype=torch.float32)
        ret = torch.tensor([s.ret for s in samples], dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Masks must match act() exactly, or the recomputed log-prob is a
        # different distribution and the importance ratio is silently wrong.
        mask_z = (torch.tensor([1.0, 0.0]) if cfg.zone_mode == "band"
                  else torch.ones(2))
        mask_a = (torch.tensor([0.0, 1.0, 1.0]) if cfg.mask_rule_channels
                  else torch.ones(3))
        mask_p = (torch.tensor([0.0, 1.0]) if cfg.mask_rule_channels
                  else torch.ones(2))

        use_pred = cfg.pred_coef > 0.0 and nets.predict_summary
        if use_pred:
            nxt = np.array([s.next_summ if s.next_summ is not None else s.summ
                            for s in samples])
            NEXTS = torch.as_tensor(nxt, dtype=torch.float32)
            # Steps whose successor is unknown must not contribute a target.
            PRED_OK = torch.tensor(
                [1.0 if (s.pred_valid and s.next_summ is not None) else 0.0
                 for s in samples], dtype=torch.float32)

        use_zdyn = cfg.zone_dyn_coef > 0.0 and nets.predict_zone_dynamics
        if use_zdyn:
            ZACT = cat("z_act")
            NDT = torch.as_tensor(
                np.concatenate([
                    s.next_zone_dt if s.next_zone_dt is not None else np.zeros(s.fz.shape[0], dtype=np.float32)
                    for s in samples
                ]),
                dtype=torch.float32,
            )
            Z_OK = torch.tensor(
                [1.0 if (s.pred_valid and s.next_zone_dt is not None) else 0.0
                 for s in samples for _ in range(s.fz.shape[0])],
                dtype=torch.float32,
            )

        freeze_disc = self._freeze_discrete()
        cur_lr = self._apply_lr()

        # Number of continuous dims that are actually learned, so the entropy
        # bonus keeps one scale whichever channels an experiment masks.
        n_active = float(mask_z.sum() + mask_a.sum() + mask_p.sum())

        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "pred": 0.0, "zdyn": 0.0, "n": 0}
        for _ in range(cfg.epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, cfg.minibatch):
                mb = np.sort(perm[start:start + cfg.minibatch])
                local = {int(s): i for i, s in enumerate(mb)}
                z_rows = np.concatenate([np.arange(z_off[s], z_off[s + 1]) for s in mb])
                a_rows = np.concatenate([np.arange(a_off[s], a_off[s + 1]) for s in mb])
                p_rows = np.concatenate([np.arange(p_off[s], p_off[s + 1]) for s in mb])
                z_own = torch.as_tensor([local[s] for s in mb for _ in range(zn[s])])
                a_own = torch.as_tensor([local[s] for s in mb for _ in range(an[s])])
                p_own = torch.as_tensor([local[s] for s in mb for _ in range(pn[s])])
                zr = torch.as_tensor(z_rows)
                ar = torch.as_tensor(a_rows)
                pr = torch.as_tensor(p_rows)

                raw_z = nets.zone_out(Z[zr])
                raw_a = nets.ahu(A[ar])
                raw_p = nets.plant(P[pr])
                mz = raw_z * mask_z
                ma = raw_a[:, :3] * mask_a
                mp = raw_p[:, :2] * mask_p
                ls_z, ls_a, ls_p = nets.clamped_log_stds()

                lp = torch.zeros(len(mb))
                lp = lp.index_add(0, z_own, gaussian_logp(UZ[zr], mz, ls_z, mask_z))
                lp = lp.index_add(0, a_own, gaussian_logp(UA[ar], ma, ls_a, mask_a))
                lp = lp.index_add(0, p_own, gaussian_logp(UP[pr], mp, ls_p, mask_p))
                # discrete: prior + scaled deviation, Bernoulli log-prob
                ahu_logits = PA[ar] + DISCRETE_DELTA_SCALE * raw_a[:, 3]
                pump_logits = PP[pr] + DISCRETE_DELTA_SCALE * raw_p[:, 2]
                if not freeze_disc:
                    lp = lp.index_add(0, a_own, bernoulli_logp_elem(ahu_logits, DA[ar]))
                    lp = lp.index_add(0, p_own, bernoulli_logp_elem(pump_logits, DP[pr]))

                mi = torch.as_tensor(mb)
                ratio = torch.exp(lp - old_logp[mi])
                s1 = ratio * adv[mi]
                s2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[mi]
                pg_loss = -torch.min(s1, s2).mean()

                v = nets.value_of(SUMM[mi])
                v_loss = torch.nn.functional.mse_loss(v, ret[mi])

                # Entropy bonus. Gaussian entropy is sum(log_std) + const, taken
                # over the *unmasked* dims only (a masked dim has no density and
                # must get no gradient), plus the Bernoulli entropy of the on/off
                # heads, which the old term left out entirely.
                ent_c = ((ls_z * mask_z).sum() + (ls_a * mask_a).sum()
                         + (ls_p * mask_p).sum()) / max(n_active, 1.0)
                if freeze_disc:
                    ent = ent_c
                else:
                    ent_d = torch.cat([bernoulli_entropy_elem(ahu_logits),
                                       bernoulli_entropy_elem(pump_logits)]).mean()
                    ent = ent_c + ent_d
                loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent

                pred_loss = torch.zeros(())
                if use_pred:
                    err = ((nets.predict_next_summary(SUMM[mi]) - NEXTS[mi]) ** 2
                           ).mean(dim=-1)
                    ok = PRED_OK[mi]
                    pred_loss = (err * ok).sum() / ok.sum().clamp(min=1.0)
                    loss = loss + cfg.pred_coef * pred_loss

                zdyn_loss = torch.zeros(())
                if use_zdyn:
                    zerr = (nets.predict_zone_dt(Z[zr], ZACT[zr]) - NDT[zr]) ** 2
                    zok = Z_OK[zr]
                    zdyn_loss = (zerr * zok).sum() / zok.sum().clamp(min=1.0)
                    loss = loss + cfg.zone_dyn_coef * zdyn_loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(nets.parameters(), cfg.max_grad_norm)
                opt.step()

                stats["pg"] += float(pg_loss.detach())
                stats["vf"] += float(v_loss.detach())
                stats["ent"] += float(ent.detach())
                stats["pred"] += float(pred_loss.detach())
                stats["zdyn"] += float(zdyn_loss.detach())
                stats["n"] += 1

        k = max(stats["n"], 1)
        return {"pg_loss": stats["pg"] / k, "v_loss": stats["vf"] / k,
                "entropy": stats["ent"] / k, "pred_loss": stats["pred"] / k,
                "zdyn_loss": stats["zdyn"] / k, "lr": cur_lr}

    # -- checkpointing ------------------------------------------------------ #
    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "nets": self.nets.state_dict(),
            "opt": self.opt.state_dict() if self.opt is not None else None,
            "cfg": self.cfg.__dict__,
            "rounds": self.rounds,
            "env_steps": self._total_env_steps,
            "scaler_ema": self.scaler.ema,
            "obs_norm": self.obs_norm.state_dict() if self.obs_norm is not None else None,
            "predict_zone_dynamics": self.cfg.zone_dyn_coef > 0.0,
            "best_eval_delta": self._best_eval_delta,
            "proc_seed": self._proc_seed,
            "proc_batch": self._proc_batch,
            "log": self.log,
            "eval_log": self.eval_log,
            "base_returns": self._base_returns,
        }, p)
        return p

    def load(self, path: str | Path) -> None:
        """Resume from a checkpoint. The pool must already be built.

        Settings that change what the weights *mean* must match, otherwise the
        run would silently continue as a different experiment: width, which
        channels are masked, how the zone head is interpreted, which rule base
        the residual sits on, and whether the dynamics head exists.
        """
        if self.nets is None:
            raise RuntimeError("build_pool() before load()")
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        saved = ckpt.get("cfg") or {}
        for key in ("hidden", "zone_mode", "mask_rule_channels", "base_policy"):
            if key in saved and saved[key] != getattr(self.cfg, key):
                raise ValueError(f"{key} mismatch: checkpoint {saved[key]!r} vs "
                                 f"config {getattr(self.cfg, key)!r}")
        saved_pred = float(saved.get("pred_coef", 0.0)) > 0.0
        if saved_pred != (self.cfg.pred_coef > 0.0):
            raise ValueError(f"pred_coef mismatch: checkpoint "
                             f"{saved.get('pred_coef', 0.0)!r} vs config "
                             f"{self.cfg.pred_coef!r} (the dynamics head exists "
                             f"in only one of them)")
        saved_zdyn = float(saved.get("zone_dyn_coef", 0.0)) > 0.0
        if saved_zdyn != (self.cfg.zone_dyn_coef > 0.0):
            raise ValueError(f"zone_dyn_coef mismatch: checkpoint "
                             f"{saved.get('zone_dyn_coef', 0.0)!r} vs config "
                             f"{self.cfg.zone_dyn_coef!r}")
        try:
            self.nets.load_state_dict(ckpt["nets"])
        except RuntimeError as exc:
            raise RuntimeError(
                f"checkpoint {path} does not fit the current networks. Checkpoints "
                f"written before the feature / shared-trunk refactor have different "
                f"input widths and parameter names and cannot be resumed.\n{exc}"
            ) from exc
        if ckpt.get("obs_norm") is not None:
            if self.obs_norm is None:
                self.obs_norm = RunningNorm(ckpt["obs_norm"]["dims"])
            self.obs_norm.load_state_dict(ckpt["obs_norm"])
            for p in self.policies:
                p.obs_norm = self.obs_norm
        opt_state = ckpt.get("opt")
        if opt_state is not None and self.opt is not None:
            try:
                self.opt.load_state_dict(opt_state)
            except ValueError as exc:
                print(f"warning: optimiser state not restored ({exc})")
        self.rounds = int(ckpt.get("rounds", 0))
        self._total_env_steps = int(ckpt.get("env_steps", 0))
        self.scaler.ema = dict(ckpt.get("scaler_ema") or {})
        self.log = list(ckpt.get("log") or [])
        self.eval_log = list(ckpt.get("eval_log") or [])
        self._base_returns = dict(ckpt.get("base_returns") or {})
        self._best_eval_delta = float(ckpt.get("best_eval_delta", float("-inf")))
        self._proc_seed = int(ckpt.get("proc_seed", self.cfg.proc_start_seed))
        self._proc_batch = int(ckpt.get("proc_batch", 0))
        # A resumed run must not replay the slice sequence of the first one.
        if self.envs is not None:
            self.envs._rng.seed(self.cfg.seed * 7919 + self.rounds)

    # -- holdout evaluation ------------------------------------------------- #
    def _eval_slices(self) -> list[Path]:
        """Pick probe slices stratified by climate.

        Taking every k-th slice by name silently skipped the harshest climate, so
        the probe reported +0.7 while the full-set evaluation was worse. One slice
        per distinct climate first, so a probe cannot miss an extreme case.
        """
        if self._eval_pool is None:
            if self.cfg.eval_split == "both":
                self._eval_pool = (
                    select_stratified_slices(load_slices("holdout_building"), self.cfg.eval_slices)
                    + select_stratified_slices(load_slices("holdout_climate"), self.cfg.eval_slices)
                )
            else:
                self._eval_pool = select_stratified_slices(
                    load_slices(self.cfg.eval_split), self.cfg.eval_slices)
        return self._eval_pool

    @torch.no_grad()
    def evaluate(self, use_base: bool = False) -> dict[str, Any]:
        """Deterministic rollout on the holdout slices, plus the base for reference."""
        picks = self._eval_slices()
        envs = SubprocEnvs(picks, jobs=len(picks))
        try:
            metas = envs.metadata()
            pols = self._new_policies(metas, deterministic=True)
            obs = envs.reset()
            T = self.cfg.eval_max_steps
            rets = np.zeros(len(picks))
            for _ in range(T):
                acts = []
                for w, pol in enumerate(pols):
                    if use_base:
                        acts.append(base_action_from(pol.base, obs[w]))
                    else:
                        acts.append(pol.act(obs[w])[0])
                res = envs.step(acts)
                for w, r in enumerate(res):
                    rets[w] += r["reward"]
                    obs[w] = r["obs"]
            labels = [Path(x).parent.name for x in envs.labels]
            return {"labels": labels, "returns": rets.tolist(),
                    "mean": float(rets.mean())}
        finally:
            envs.close()

    def probe(self) -> dict[str, Any]:
        """Evaluate the current policy against the cached base returns."""
        cfg = self.cfg
        cur = self.evaluate(use_base=False)
        if not self._base_returns:
            base = self.evaluate(use_base=True)
            self._base_returns = dict(zip(base["labels"], base["returns"]))
        per = []
        for lab, r in zip(cur["labels"], cur["returns"]):
            b = self._base_returns.get(lab)
            per.append({"slice": lab, "policy": r, "base": b,
                        "delta": None if b is None else r - b})
        deltas = [p["delta"] for p in per if p["delta"] is not None]
        rec = {"round": self.rounds, "env_steps": self._total_env_steps,
               "split": cfg.eval_split,
               "mean_policy": cur["mean"],
               "mean_base": float(np.mean([p["base"] for p in per
                                           if p["base"] is not None])) if deltas else None,
               "mean_delta": float(np.mean(deltas)) if deltas else None,
               "per_slice": per}
        self.eval_log.append(rec)
        return rec

    # -- loop --------------------------------------------------------------- #
    def train(self, total_env_steps: int, verbose: bool = True) -> list[dict]:
        self._target_total_steps = int(total_env_steps)
        if self.envs is None:
            self.build_pool()
        if verbose:
            chk = verify_zero_residual(self)
            if self.rounds == 0:
                print(f"zero-residual check (at init): {chk}  (both must be 0.0)")
            else:
                print(f"resumed at round {self.rounds}: the residual is already "
                      f"displaced {chk} -- non-zero here is expected, not a failure")
            print(f"pool: {len(self.pool)} slices, {self.cfg.workers} workers -> "
                  f"{Path(self.envs.envs.labels[0]).parent.name}")
            print(f"{'round':>5}{'env steps':>11}{'sum reward':>12}{'reward/ep':>11}"
                  f"{'pg':>8}{'vf':>8}{'ent':>7}{'eps':>5}{'wall':>6}")
        t0 = time.perf_counter()
        while self._total_env_steps < total_env_steps:
            trajs = self.collect()
            round_reward = float(sum(s.raw_reward for tr in trajs for s in tr))
            flat = self.add_gae(trajs)
            stats = self.update(flat)
            self.rounds += 1
            summ = self.envs.summary()
            rec = {"round": self.rounds, "env_steps": self._total_env_steps,
                   "episodes": summ.get("episodes", 0),
                   "mean_return": summ.get("mean_return", float("nan")),
                   "round_sum_reward": round_reward,
                   "wall_s": time.perf_counter() - t0, **stats}
            self.log.append(rec)
            if verbose and self.rounds % 5 == 0:
                print(f"{self.rounds:>5}{self._total_env_steps:>11,}"
                      f"{round_reward:>12.2f}{rec['mean_return']:>11.1f}"
                      f"{stats['pg_loss']:>8.3f}{stats['v_loss']:>8.2f}"
                      f"{stats['entropy']:>7.2f}{rec['episodes']:>5}{rec['wall_s']:>6.0f}")
            if self.cfg.eval_every and self.rounds % self.cfg.eval_every == 0:
                e = self.probe()
                if verbose:
                    d = e["mean_delta"]
                    bs = e["mean_base"]
                    print(f"  eval @ round {self.rounds}: policy {e['mean_policy']:.2f}  "
                          f"base {bs if bs is None else round(bs, 2)}  "
                          f"delta {d if d is None else round(d, 2)}  "
                          f"({e['split']})")
                if e["mean_delta"] is not None and float(e["mean_delta"]) > self._best_eval_delta:
                    self._best_eval_delta = float(e["mean_delta"])
                    if self.cfg.save_path:
                        sp = Path(self.cfg.save_path)
                        best_p = sp.with_name(f"{sp.stem}_best{sp.suffix}")
                        self.save(best_p)
                        if verbose:
                            print(f"  NEW BEST -> {best_p} (delta={self._best_eval_delta:+.2f})")
            if self.rounds % self.cfg.refresh_every == 0:
                self.build_pool()
            if (self.cfg.save_every and self.cfg.save_path
                    and self.rounds % self.cfg.save_every == 0):
                self.save(self.cfg.save_path)
                if verbose:
                    print(f"  checkpoint -> {self.cfg.save_path}")
        return self.log
