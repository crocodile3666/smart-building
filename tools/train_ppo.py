"""Train the residual PPO policy on 5-day slices.

    python tools/train_ppo.py --steps 1000000 --workers 4 --eval-every 25

Starts from the rule base because the residual head is zero-initialised, so the
first rollout is exactly that controller. Checkpoints are written periodically so
a time-limited host (a Kaggle session, a laptop lid) never loses more than
``--save-every`` rounds, and ``--resume`` continues where it stopped.

    python tools/train_ppo.py --resume checkpoints/ppo_v1.pt --steps 2000000

Windows / Kaggle note: runnable code stays behind ``if __name__ == "__main__"``
because ``spawn`` re-imports ``__main__`` in every worker.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT")
             or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import CHECKPOINTS, KIT, TRAIN_DATA, add_to_sys_path  # noqa: E402

add_to_sys_path()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from tools.ppo import Config, PPOTrainer, verify_zero_residual  # noqa: E402
from tools.residual_policy import base_action_from  # noqa: E402
from tools.subproc_env import load_slices  # noqa: E402


def diagnostics(trainer: PPOTrainer) -> dict:
    """Evidence that the residual and the on/off heads actually moved."""
    obs = trainer.envs.last_obs
    worst_c = 0.0
    flips = total_d = 0
    for w, pol in enumerate(trainer.policies):
        pol.deterministic = True
        a_res, _ = pol.act(obs[w])
        a_base = base_action_from(pol.base, obs[w])
        worst_c = max(worst_c, float(np.max(np.abs(
            a_res["continuous_action"] - a_base["continuous_action"]))))
        flips += int(np.sum(a_res["discrete_action"] != a_base["discrete_action"]))
        total_d += int(a_res["discrete_action"].size)
        pol.deterministic = False
    sd = trainer.nets.state_dict()
    return {
        "max_abs_residual": worst_c,
        "discrete_flips": flips,
        "discrete_total": total_d,
        "w_ahu_run": float(sd["ahu.4.weight"][3].abs().max()),
        "w_pump_run": float(sd["plant.4.weight"][2].abs().max()),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1_000_000,
                    help="total env steps to train (counts steps x workers)")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel simulators; use os.cpu_count() on a fresh host")
    ap.add_argument("--rollout", type=int, default=256,
                    help="steps per worker per round")
    ap.add_argument("--split", default="train")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--refresh-every", type=int, default=10)
    ap.add_argument("--base", default="pid_water",
                    choices=["pid_water", "boost_cold", "smart_rule", "smart_mpc",
                             "pid", "fixed_setpoint", "all_off"],
                    help="rule base the residual starts from")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--eval-slices", type=int, default=2)
    ap.add_argument("--eval-split", default="holdout_building",
                    choices=["holdout_building", "holdout_climate", "both"])
    ap.add_argument("--save-every", type=int, default=5,
                    help="rounds between checkpoints (0 disables)")
    ap.add_argument("--save", default=str(CHECKPOINTS / "ppo_residual.pt"))
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--mask-rule-channels", action="store_true",
                    help="A: freeze supply-air / supply-water temperature residuals")
    ap.add_argument("--zone-mode", default="free", choices=["free", "band"],
                    help="B: 'band' = one learned band offset per zone")
    ap.add_argument("--pred-coef", type=float, default=0.0,
                    help="C: weight of the next-summary prediction loss")
    ap.add_argument("--zone-dyn-coef", type=float, default=0.0,
                    help="weight of the action-conditioned zone dT prediction loss")
    ap.add_argument("--obs-norm", action="store_true",
                    help="enable online Welford RunningNorm on entity features")
    ap.add_argument("--curriculum", action="store_true",
                    help="2-stage curriculum: freeze discrete residuals for first 40% of steps")
    ap.add_argument("--freeze-discrete", action="store_true",
                    help="permanently freeze discrete residuals (keep base on/off)")
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"],
                    help="learning rate schedule")
    ap.add_argument("--lr-min-frac", type=float, default=0.1,
                    help="minimum LR fraction at end of cosine schedule")
    ap.add_argument("--obs-norm-freeze-frac", type=float, default=0.0,
                    help="freeze obs_norm stats after this fraction of steps (0=never)")
    ap.add_argument("--rolling-proc", action="store_true",
                    help="online rolling procedural building randomization")
    ap.add_argument("--rolling-proc-frac", type=float, default=0.75,
                    help="fraction of workers using fresh procedural buildings each refresh")
    ap.add_argument("--proc-start-seed", type=int, default=2000,
                    help="starting seed for rolling procedural buildings")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    torch.set_num_threads(1)  # the simulators already own the cores
    print(f"{TRAIN_DATA=}\n{KIT=}\ncheckpoints -> {Path(a.save).parent}")

    cfg = Config(workers=a.workers, rollout_steps=a.rollout, epochs=a.epochs,
                 lr=a.lr, hidden=a.hidden, refresh_every=a.refresh_every,
                 seed=a.seed, eval_every=a.eval_every, eval_slices=a.eval_slices,
                 base_policy=a.base, mask_rule_channels=a.mask_rule_channels,
                 zone_mode=a.zone_mode, pred_coef=a.pred_coef,
                 zone_dyn_coef=a.zone_dyn_coef, use_obs_norm=a.obs_norm,
                 curriculum=a.curriculum, freeze_discrete=a.freeze_discrete,
                 lr_schedule=a.lr_schedule, lr_min_frac=a.lr_min_frac,
                 obs_norm_freeze_frac=a.obs_norm_freeze_frac,
                 rolling_proc=a.rolling_proc, rolling_proc_frac=a.rolling_proc_frac,
                 proc_start_seed=a.proc_start_seed,
                 eval_split=a.eval_split, save_every=a.save_every,
                 save_path=a.save)
    if cfg.refresh_every * cfg.rollout_steps < 2160:
        print(f"warning: {cfg.refresh_every} x {cfg.rollout_steps} = "
              f"{cfg.refresh_every*cfg.rollout_steps} steps per slice before a "
              f"refresh; under 1.5 episodes. Consider --refresh-every 10.")

    trainer = PPOTrainer(cfg, split=a.split)
    exit_code = 0
    try:
        trainer.build_pool()
        if a.resume:
            trainer.load(a.resume)
            print(f"resumed: round={trainer.rounds} "
                  f"env_steps={trainer._total_env_steps:,}")
        trainer.train(a.steps)
    except KeyboardInterrupt:
        print("\ninterrupted -- saving what we have")
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            out = trainer.save(a.save)
            log_dir = out.parent
            (log_dir / "train_log.json").write_text(json.dumps(trainer.log, indent=2))
            if trainer.eval_log:
                (log_dir / "eval_log.json").write_text(
                    json.dumps(trainer.eval_log, indent=2))
            print(f"\nsaved {out}")
            print(f"  rounds={trainer.rounds}  env_steps={trainer._total_env_steps:,}")
            if trainer.log:
                print(f"  mean episode return: {trainer.log[0].get('mean_return')}"
                      f" -> {trainer.log[-1].get('mean_return')}")
            d = diagnostics(trainer)
            print(f"  max |residual|: {d['max_abs_residual']:.4f} (0.0 at init)")
            print(f"  on/off differing from base: {d['discrete_flips']}/{d['discrete_total']}")
            print(f"  on/off head weights: ahu_run={d['w_ahu_run']:.5f} "
                  f"pump_run={d['w_pump_run']:.5f} (0.0 at init)")
            if trainer.eval_log:
                e = trainer.eval_log[-1]
                print(f"  last holdout probe: policy {e['mean_policy']:.2f}  "
                      f"base {e['mean_base']}  delta {e['mean_delta']}")
            if trainer._best_eval_delta > float("-inf"):
                print(f"  best holdout delta: {trainer._best_eval_delta:+.2f}")
        except Exception:
            traceback.print_exc()
            exit_code = exit_code or 1
        finally:
            trainer.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
