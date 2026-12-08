"""Evaluate a trained residual checkpoint against its rule base.

The in-training probe is a 3-slice, 1-split signal. This runs the checkpoint on
full holdout splits and reports the deterministic policy next to the rule base on
exactly the same slices, which is the number that decides whether the residual is
worth anything.

    python tools/eval_policy.py --ckpt checkpoints/ppo_boost.pt --slices 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT")
             or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import KIT  # noqa: E402


def _task(task: dict) -> dict:
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    import numpy as np
    import torch

    from smart_buildings.evaluate import (create_building_meta_data,
                                          load_hybrid_environment, validate_action)
    from tools.features import RunningNorm
    from tools.residual_policy import ResidualNets, ResidualPolicy
    from tools.rules import make_base

    gin = Path(task["gin"])
    env = load_hybrid_environment(gin)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, gin.parent)
    spec = env.action_spec()

    pol = None
    if task["mode"] == "policy":
        ck = torch.load(task["ckpt"], map_location="cpu", weights_only=False)
        cfg = ck.get("cfg") or {}
        base_name = cfg.get("base_policy", "pid_water")
        probe = ResidualPolicy(meta, None, None)  # type: ignore[arg-type]
        fs = probe.fs
        # Every setting that changes what the weights mean must be rebuilt from
        # the checkpoint, or the run evaluates a different policy than the one
        # that was trained (extra dynamics head, unfrozen channels, a band gain
        # read as a raw damper residual).
        nets = ResidualNets(
            fs.zone_dim, fs.ahu_dim, fs.plant_dim, fs.summary_dim,
            hidden=int(cfg.get("hidden", 128)),
            predict_summary=float(cfg.get("pred_coef", 0.0)) > 0.0,
            predict_zone_dynamics=float(cfg.get("zone_dyn_coef", 0.0)) > 0.0,
        )
        nets.load_state_dict(ck["nets"])
        nets.eval()
        obs_norm = None
        if ck.get("obs_norm") is not None:
            obs_norm = RunningNorm(ck["obs_norm"]["dims"])
            obs_norm.load_state_dict(ck["obs_norm"])
        torch.set_num_threads(1)
        pol = ResidualPolicy(
            meta, nets, make_base(base_name, meta), deterministic=True,
            mask_rule_channels=bool(cfg.get("mask_rule_channels", False)),
            zone_mode=str(cfg.get("zone_mode", "free")),
            obs_norm=obs_norm,
            freeze_discrete=bool(cfg.get("freeze_discrete", False)))
        pol.reset()
    else:
        base_name = task["base"]

    # Construct the base ONCE: rebuilding it per step resets the PID integral
    # terms every tick, which silently changes the controller being compared to.
    base_pol = None
    if pol is None:
        base_pol = make_base(base_name, meta)

    obs = env.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
    total = 0.0
    n = 0
    for _ in range(int(task["steps"])):
        act = (pol.act(obs)[0] if pol is not None else base_pol.get_action(obs))
        obs, r, term, trunc, _ = env.step(validate_action(act, spec))
        total += float(r)
        n += 1
        if term or trunc:
            break
    return {"slice": gin.parent.name, "mode": task["mode"], "steps": n,
            "score": abs(total) / max(n, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(_ROOT / "checkpoints" / "ppo_boost.pt"))
    ap.add_argument("--splits", nargs="+", default=["holdout_building", "holdout_climate"])
    ap.add_argument("--slices", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args(argv)

    from tools.subproc_env import load_slices, select_stratified_slices

    import torch

    raw = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    base_name = (raw.get("cfg") or {}).get("base_policy", "pid_water")
    print(f"checkpoint {a.ckpt}")
    print(f"base policy: {base_name}   rounds={raw.get('rounds')}  "
          f"env_steps={raw.get('env_steps'):,}\n")

    all_rows = []
    for split in a.splits:
        picks = select_stratified_slices(load_slices(split), a.slices)
        tasks = []
        for g in picks:
            for mode in ("policy", "base"):
                tasks.append({"gin": str(g), "mode": mode, "ckpt": str(Path(a.ckpt).resolve()),
                              "base": base_name, "steps": a.steps})
        rows = []
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = {ex.submit(_task, t): t for t in tasks}
            for f in as_completed(futs):
                t = futs[f]
                try:
                    rows.append(f.result())
                except Exception as exc:  # noqa: BLE001
                    print(f"  FAILED {t['gin']} {t['mode']}: {type(exc).__name__}: {exc}")
        print(f"=== {split} ({len(picks)} slices) ===")
        print(f"{'slice':<44}{'policy':>10}{'base':>10}{'delta':>10}")
        ds = []
        for g in picks:
            nm = g.parent.name
            pol = next((r for r in rows if r["slice"] == nm and r["mode"] == "policy"), None)
            bas = next((r for r in rows if r["slice"] == nm and r["mode"] == "base"), None)
            if not pol or not bas:
                continue
            d = pol["score"] - bas["score"]
            ds.append(d)
            print(f"{nm:<44}{pol['score']:>10.5f}{bas['score']:>10.5f}{d:>+10.5f}")
        if ds:
            import numpy as np
            mean_d = float(np.mean(ds))
            mean_p = float(np.mean([r["score"] for r in rows if r["mode"] == "policy"]))
            mean_b = float(np.mean([r["score"] for r in rows if r["mode"] == "base"]))
            print(f"{'MEAN':<44}{mean_p:>10.5f}{mean_b:>10.5f}{mean_d:>+10.5f}"
                  f"   ({100*mean_d/mean_b:+.1f}%)")
            print(f"  policy better on {sum(d < 0 for d in ds)}/{len(ds)} slices\n")
        all_rows += rows

    out = _ROOT / "logs" / "eval_policy.json"
    out.write_text(json.dumps({"ckpt": a.ckpt, "base": base_name, "rows": all_rows}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
