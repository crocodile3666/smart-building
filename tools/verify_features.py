"""Verify every feature index resolves, and that denormalisation is exact.

A silent -1 index is the dangerous case: ``_v()`` returns 0.0 and the network
trains on a constant. This asserts that nothing in the zone / ahu / plant slots
is missing, and that every value the simulator z-scores comes back in its
physical range (a wrong denormalisation puts a valve opening or a pump pressure
outside it).
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SMARTB_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(ROOT))
from tools.paths import KIT, TRAIN_DATA  # noqa: E402

os.chdir(KIT)
sys.path.insert(0, str(KIT))

import numpy as np  # noqa: E402

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment  # noqa: E402
from tools.features import N_GLOBAL, FeatureSpec, RunningNorm, extract_zone_geometry  # noqa: E402
from tools.residual_policy import ResidualNets, ResidualPolicy, base_action_from  # noqa: E402
from tools.rules import make_base  # noqa: E402

slices = sorted(TRAIN_DATA.glob("train/*/config.gin"))
if not slices:  # fall back to the shipped scenarios when no slices were generated
    slices = sorted((KIT / "smart_buildings" / "training_scenarios").glob("*/*/config.gin"))
seen = set()
picks = []
for g in slices:
    b = g.parent.name.split("__")[0] if "__" in g.parent.name else g.parent.parent.name
    if b not in seen:
        seen.add(b)
        picks.append(g)


def check(cond: bool, msg: str, problems: list) -> None:
    if not cond:
        problems.append(msg)


bad = 0
assert N_GLOBAL == 9, f"N_GLOBAL={N_GLOBAL}, expected 9 (d_oat + dow_cos must be present)"
for gin in picks:
    env = load_hybrid_environment(gin)
    env.metrics_path = None
    meta = create_building_meta_data(env, gin.parent)
    try:
        fs = FeatureSpec(meta)
    except ValueError as e:
        print(f"{gin.parent.name}: FEATURE ERROR {e}")
        bad += 1
        continue
    miss_z = [(i, k) for i, s in enumerate(fs.zone_slots) for k, v in s.items() if v < 0]
    miss_a = list(fs.missing_ahu_slots)
    miss_p = [k for k, v in fs.hws.items() if v < 0]
    miss_x = [k for k, v in fs.aux.items() if v < 0]
    problems: list[str] = []

    obs = env.reset()
    obs = obs[0] if isinstance(obs, tuple) else obs
    ch = fs.sample(obs)
    z, plant = ch["zone"], ch["plant"]
    check(bool(np.all((z["damper"] >= -1e-6) & (z["damper"] <= 1 + 1e-6))),
          f"damper out of [0,1]: {z['damper'].min():.3f}..{z['damper'].max():.3f}", problems)
    check(bool(np.all((z["reheat"] >= -1e-6) & (z["reheat"] <= 1 + 1e-6))),
          f"reheat out of [0,1]: {z['reheat'].min():.3f}..{z['reheat'].max():.3f}", problems)
    check(plant["run"] in (0.0, 1.0) or abs(plant["run"] - round(plant["run"])) < 1e-6,
          f"hws run_status not 0/1: {plant['run']}", problems)
    check(-1e-6 <= plant["dp_sp"] <= 20.0 + 1e-6,
          f"differential pressure setpoint out of [0,20]: {plant['dp_sp']}", problems)
    check(bool(np.all((z["temp"] > 250) & (z["temp"] < 330))),
          "zone temperature outside 250..330 K", problems)

    feats = fs.build(obs)
    for key, arr in feats.items():
        check(bool(np.all(np.isfinite(arr))), f"non-finite features in {key}", problems)
    check(fs.zone_dim == 26 and fs.ahu_dim == 26 and fs.plant_dim == 20 and fs.summary_dim == 23,
          f"unexpected dims: {(fs.zone_dim, fs.ahu_dim, fs.plant_dim, fs.summary_dim)}", problems)
    check(feats["zone"].shape == (fs.n_zones, fs.zone_dim), "zone feature shape", problems)
    check(feats["ahu"].shape == (fs.n_ahus, fs.ahu_dim), "ahu feature shape", problems)
    check(feats["plant"].shape == (1, fs.plant_dim), "plant feature shape", problems)
    check(feats["summary"].shape == (fs.summary_dim,), "summary feature shape", problems)

    geom = extract_zone_geometry(meta)
    if fs.n_zones > 1:
        check(float(geom["area_log_norm"].std()) > 1e-4 or float(geom["exterior_ratio"].std()) > 1e-4,
              "zone geometry features are constant across zones", problems)

    prev_t = fs._prev_temp.copy() if fs._prev_temp is not None else None
    prev_o = fs._prev_oat
    _ = fs.build(obs, update_state=False)
    check((prev_t is None and fs._prev_temp is None) or (prev_t is not None and np.allclose(prev_t, fs._prev_temp)),
          "build(update_state=False) mutated _prev_temp", problems)
    check(prev_o == fs._prev_oat, "build(update_state=False) mutated _prev_oat", problems)

    rn = RunningNorm({"zone": fs.zone_dim, "ahu": fs.ahu_dim, "plant": fs.plant_dim, "summary": fs.summary_dim})
    id_feats = rn.normalize(feats)
    check(np.allclose(id_feats["zone"], feats["zone"]), "RunningNorm not identity when count < 2", problems)
    rn.update(feats)
    rn.update({k: v + 1.0 for k, v in feats.items()})
    normed = rn.normalize(feats)
    check(not np.allclose(normed["zone"], feats["zone"]), "RunningNorm did not normalize after updates", problems)

    nets = ResidualNets(fs.zone_dim, fs.ahu_dim, fs.plant_dim, fs.summary_dim,
                        predict_summary=True, predict_zone_dynamics=True)
    pol = ResidualPolicy(meta, nets, make_base("smart_mpc", meta), deterministic=True)
    a_res, _ = pol.act(obs)
    pol.reset()
    a_base = base_action_from(make_base("smart_mpc", meta), obs)
    max_diff = float(np.max(np.abs(a_res["continuous_action"] - a_base["continuous_action"])))
    d_diff = int(np.sum(a_res["discrete_action"] != a_base["discrete_action"]))
    check(max_diff == 0.0 and d_diff == 0, f"zero-residual check failed: {max_diff} / {d_diff}", problems)

    ok = not (miss_z or miss_a or miss_p or miss_x or problems)
    bad += 0 if ok else 1
    print(f"{gin.parent.name:<46} V={fs.n_zones:<3} K={fs.n_ahus:<2} "
          f"zone_miss={len(miss_z)} ahu_miss={len(miss_a)} "
          f"plant_miss={len(miss_p)} aux_miss={len(miss_x)}  "
          f"{'OK' if ok else 'FAIL'}")
    for p in problems:
        print(f"    PROBLEM: {p}")
    print(f"    ahu temp {ch['ahu']['temp']}  sp {ch['ahu']['sp'].round(1)}  "
          f"run {ch['ahu']['run']}  water {plant['water']:.1f}")
    print(f"    damper {z['damper'][:4].round(2)} reheat {z['reheat'][:4].round(2)} "
          f"hws_run {plant['run']} dp_sp {plant['dp_sp']:.1f}")
    print(f"    zone_ahu {fs.zone_ahu[:12]} ...")

print("\nfailures:", bad)
raise SystemExit(1 if bad else 0)
