"""Verify the claims in the competition analysis against the live simulator.

Checks:
  1. metadata index groups (esp. that pressure_indices holds the pump dP last)
  2. observation length formula  obs_len = 6*V + 15*K + 58
  3. which observation fields are z-scored vs passed through raw
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

KIT = Path(r"D:\smart-building\kit")
sys.path.insert(0, str(KIT))

from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment  # noqa: E402

SCEN = KIT / "smart_buildings" / "training_scenarios"


def inspect(building: str, weather: str) -> None:
    gin_path = SCEN / building / weather / "config.gin"
    print("=" * 78)
    print(f"{building} / {weather}")
    print("=" * 78)

    env = load_hybrid_environment(gin_path)
    meta = create_building_meta_data(env, gin_path.parent)

    K = len(meta["temp_indices"])
    V = len(meta["zone_temp_indices"])
    n_cont = meta["n_continuous_action"]
    n_disc = meta["n_discrete_action"]
    obs_len = len(meta["observation_field_names"])

    print(f"K (AHU)              = {K}")
    print(f"V (zones)            = {V}")
    print(f"discrete action      = {n_disc}   (expect K+1 = {K+1})")
    print(f"continuous action    = {n_cont}   (expect 3K+2+2V = {3*K+2+2*V})")
    print(f"observation length   = {obs_len}   (formula 6V+15K+58 = {6*V+15*K+58})")

    print("\n-- index groups --")
    print(f"temp_indices          = {meta['temp_indices']}")
    print(f"pressure_indices      = {meta['pressure_indices']}   len={len(meta['pressure_indices'])}")
    print(f"water_indices         = {meta['water_indices']}")
    print(f"recirculation_indices = {meta['recirculation_indices']}")
    zone_keys = sorted(meta["zone_action_indices"])
    print(f"zone_action_indices   : {len(zone_keys)} devices, first={zone_keys[0]} -> "
          f"{meta['zone_action_indices'][zone_keys[0]]}")

    fields = meta["observation_field_names"]
    print("\n-- observation layout (first 8 / last 8) --")
    for i in range(4):
        print(f"  [{i:3d}] {fields[i]}")
    print("   ...")
    for i in range(max(0, obs_len - 5), obs_len):
        print(f"  [{i:3d}] {fields[i]}")

    # Which fields actually get a normalizer entry?
    consts = env.observation_normalizer._normalization_constants
    norm_names = sorted(str(k) for k in consts)
    print(f"\n-- normalizer entries ({len(norm_names)}) --")
    for n in norm_names:
        c = consts[n]
        print(f"  {n:52s} mean={c.sample_mean:8.2f} var={c.sample_variance:9.2f}")

    hit = [f for f in fields if str(f) in consts]
    miss = [f for f in fields if str(f) not in consts]
    print(f"\n  fields WITH a normalizer entry : {len(hit)}")
    print(f"  fields WITHOUT (passed raw)    : {len(miss)}")

    # Live observation values for a handful of telling fields.
    obs, _info = env.reset()
    obs = np.asarray(obs, dtype=np.float64).ravel()
    print(f"\n-- live observation sample (len={obs.size}) --")
    probe = [
        "VAV_1_zone_air_temperature_sensor",
        "VAV_1_zone_air_heating_temperature_setpoint_sensor",
        "VAV_1_zone_air_cooling_temperature_setpoint_sensor",
        "VAV_1_supply_air_damper_percentage_command",
        "VAV_1_supply_air_flowrate_setpoint",
    ]
    for name in probe:
        if name in fields:
            i = fields.index(name)
            v = obs[i]
            tag = "z-scored" if name in consts else "RAW PASS-THROUGH"
            # invert if normalized so we can show the physical value
            native = ""
            if name in consts:
                c = consts[name]
                native = f"  -> native ~ {v*np.sqrt(c.sample_variance)+c.sample_mean:.2f}"
            print(f"  {name:56s} obs={v:9.3f}  [{tag}]{native}")
    # ahu / hws / aux probes
    for pattern in ("ahu_1_outside_air_temperature_sensor",
                    "ahu_1_supply_air_static_pressure_sensor",
                    "ahu_1_recirculation_percentage_command",
                    "hws_supply_water_temperature_setpoint",
                    "hws_supply_water_temperature_sensor",
                    "num_occupants",
                    "comfort_mode_now"):
        matches = [f for f in fields if str(f) == pattern]
        for name in matches:
            i = fields.index(name)
            tag = "z-scored" if name in consts else "RAW PASS-THROUGH"
            print(f"  {name:56s} obs={obs[i]:9.3f}  [{tag}]")
    print()


if __name__ == "__main__":
    inspect("building_train_1", "fairbanks_1")
    inspect("building_train_8", "fairbanks_8")
