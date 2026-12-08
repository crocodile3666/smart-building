"""Render the kit's OWN plots, so we can see what the original example looks like.

``SimulationTracker.plot_overview`` / ``plot_ahu`` / ``plot_rewards`` end in
``plt.show()``, which does nothing under a headless backend. This patches show()
away and saves each figure instead, plus a floor-plan render.

    python tools/official_plots.py --slice building_train_1__minneapolis__doy037
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(os.environ.get("SMARTB_ROOT")
             or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(_ROOT))

from tools.paths import KIT  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slice", default="building_train_1__minneapolis__doy037")
    ap.add_argument("--policy", default="pid_water")
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--outdir", default=str(_ROOT / "viz" / "official"))
    ap.add_argument("--render-step", type=int, default=-1,
                    help="also render the floor plan at this step (-1 = skip)")
    a = ap.parse_args(argv)

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.show = lambda *args, **kwargs: None      # make the tracker's show() a no-op

    from smart_buildings.baselines.fixed_setpoint import FixedSetpointPolicy
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
    from smart_buildings.evaluate import (create_building_meta_data,
                                          load_hybrid_environment, validate_action)
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

    gin = Path(a.slice)
    if not gin.is_file():
        hits = sorted(_ROOT.glob(f"train_data/*/{a.slice}/config.gin"))
        if not hits:
            sys.exit(f"not found: {a.slice}")
        gin = hits[0].resolve()

    env = load_hybrid_environment(gin)
    env.metrics_path = None
    meta = create_building_meta_data(env, gin.parent)
    spec = env.action_spec()
    pol = (PIDWaterResetPolicy if a.policy == "pid_water" else FixedSetpointPolicy)(meta, None)

    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=True)
    tracker.reset()
    obs = tracker.last_obs
    print(f"running {a.policy} on {gin.parent.name} for {a.steps} steps ...", flush=True)
    for _ in range(a.steps):
        obs, _r, term, trunc, _ = tracker.step(validate_action(pol.get_action(obs), spec))
        if term or trunc:
            break
    print(f"  {len(tracker.rewards)} steps, snapshots={len(tracker.temp_snapshots)}")

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    jobs = [("overview", tracker.plot_overview, {}),
            ("ahu", tracker.plot_ahu, {}),
            ("rewards", tracker.plot_rewards, {})]
    for name, fn, kw in jobs:
        plt.close("all")
        try:
            fn(**kw)
            fig = plt.gcf()
            p = outdir / f"{name}.png"
            fig.savefig(p, dpi=130, bbox_inches="tight", facecolor="#0d1117" if False else None)
            print(f"  wrote {p}  ({p.stat().st_size/1024:.0f} KiB)")
        except Exception as exc:  # noqa: BLE001
            print(f"  {name} FAILED: {type(exc).__name__}: {exc}")
        finally:
            plt.close("all")

    if a.render_step >= 0:
        plt.close("all")
        try:
            tracker.render(a.render_step)
            fig = plt.gcf()
            p = outdir / f"render_{a.render_step}.png"
            fig.savefig(p, dpi=130, bbox_inches="tight")
            print(f"  wrote {p}  ({p.stat().st_size/1024:.0f} KiB)")
        except Exception as exc:  # noqa: BLE001
            print(f"  render FAILED: {type(exc).__name__}: {exc}")
        finally:
            plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
