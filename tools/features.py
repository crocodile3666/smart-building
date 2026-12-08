"""Metadata-driven feature extraction for the residual PPO policy.

Two facts about the observation, both established in the competition analysis,
drive the design here:

  * its length changes with the building, and the *order* is device-id sorted
    (so ``VAV_10`` precedes ``VAV_2``) -- offsets must never be assumed;
  * its scale is mixed: ``StandardScoreObservationNormalizer`` normalizes a
    field if and only if its exact ``measurement_name`` (the observation field
    name after stripping the device prefix) is a key in
    ``observation_normalization_metadata``.

Both are resolved once, in ``FeatureSpec.__init__``, by building per-entity slot
tables from ``observation_field_names`` and precomputing the exact per-slot
denormalization parameters from ``observation_normalization_metadata``.

Shapes are fixed per entity type, which is what lets one set of weights serve any
building::

    zone entities  (V x zone_dim)
    ahu  entities  (K x ahu_dim)
    plant entity   (1 x plant_dim)
    summary        (summary_dim)   <- fixed size, for the value net

All values are rescaled to O(1) so one learning rate works across building sizes.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

# Physical anchors used only for rescaling, never for control.
T_REF, T_SCALE = 295.0, 10.0
DEV_SCALE = 5.0  # matches productivity_deviation_ref (5 K)
P_SCALE = 2000.0
FLOW_SCALE = 2.0
OCC_SCALE = 50.0
REQ_SCALE = 10.0
WATER_REF, WATER_SCALE = 330.0, 20.0
DP_SCALE = 10.0

N_GLOBAL = 9


def _natural_key(name: str):
    """Sort VAV_2 before VAV_10."""
    m = re.search(r"(\d+)", name)
    return (name[: m.start()] if m else name, int(m.group(1)) if m else 0)


def extract_zone_geometry(building_meta_data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute per-zone (area_log_norm, exterior_ratio) from zone_map / floor_plan.

    Called in the worker process before dropping MB-scale floor_plan/zone_map arrays.
    """
    existing = building_meta_data.get("zone_geometry")
    if isinstance(existing, dict) and "area_log_norm" in existing and "exterior_ratio" in existing:
        return {
            "area_log_norm": np.asarray(existing["area_log_norm"], dtype=np.float32),
            "exterior_ratio": np.asarray(existing["exterior_ratio"], dtype=np.float32),
        }

    zone_ids = sorted(building_meta_data.get("zone_action_indices", {}), key=_natural_key)
    n_zones = len(zone_ids)
    area_out = np.full(n_zones, 0.5, dtype=np.float32)
    ext_out = np.full(n_zones, 0.25, dtype=np.float32)

    zm = building_meta_data.get("zone_map")
    if zm is None:
        zm = building_meta_data.get("floor_plan")
    if zm is None or n_zones == 0:
        return {"area_log_norm": area_out, "exterior_ratio": ext_out}

    zm = np.asarray(zm)
    try:
        from scipy import ndimage as ndi
        labels, n_comp = ndi.label(zm == 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        ext_mask = ndi.binary_dilation(zm == 2, iterations=3)
    except Exception:
        return {"area_log_norm": area_out, "exterior_ratio": ext_out}

    if n_comp <= 0:
        return {"area_log_norm": area_out, "exterior_ratio": ext_out}

    # Build component id lookup from zone_id ("VAV_12" -> 12)
    comp_stats: dict[int, tuple[float, float]] = {}
    slices = ndi.find_objects(labels)
    for comp_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_lbl = labels[sl] == comp_id
        area_px = float(sub_lbl.sum())
        if area_px <= 0:
            continue
        eroded = ndi.binary_erosion(sub_lbl)
        boundary = sub_lbl & ~eroded
        perim = float(boundary.sum())
        ext_px = float((boundary & ext_mask[sl]).sum()) if perim > 0 else 0.0
        area_log = float(np.clip((math.log1p(area_px) - 5.0) / 6.0, 0.0, 1.5))
        ext_ratio = float(np.clip(ext_px / max(perim, 1.0), 0.0, 1.0))
        comp_stats[comp_id] = (area_log, ext_ratio)

    for i, zid in enumerate(zone_ids):
        m = re.search(r"(\d+)$", zid)
        if m:
            cid = int(m.group(1))
            if cid in comp_stats:
                area_out[i], ext_out[i] = comp_stats[cid]

    return {"area_log_norm": area_out, "exterior_ratio": ext_out}


class RunningNorm:
    """Serializable per-entity-type Welford running normalizer."""

    def __init__(self, dims: dict[str, int], clip: float = 10.0) -> None:
        self.dims = {k: int(v) for k, v in dims.items()}
        self.clip = float(clip)
        self.count: dict[str, int] = {k: 0 for k in self.dims}
        self.mean: dict[str, np.ndarray] = {k: np.zeros(d, dtype=np.float64) for k, d in self.dims.items()}
        self.m2: dict[str, np.ndarray] = {k: np.ones(d, dtype=np.float64) for k, d in self.dims.items()}

    def update(self, feats: dict[str, np.ndarray]) -> None:
        for k, d in self.dims.items():
            if k not in feats:
                continue
            x = np.asarray(feats[k], dtype=np.float64)
            if x.ndim == 1:
                x = x[None, :]
            if x.shape[0] == 0 or x.shape[1] != d:
                continue
            n_b = x.shape[0]
            b_mean = x.mean(axis=0)
            b_var = x.var(axis=0)
            n_a = self.count[k]
            if n_a == 0:
                self.mean[k] = b_mean
                self.m2[k] = b_var * n_b
                self.count[k] = n_b
            else:
                n_tot = n_a + n_b
                delta = b_mean - self.mean[k]
                self.mean[k] = self.mean[k] + delta * (n_b / n_tot)
                self.m2[k] = self.m2[k] + b_var * n_b + (delta * delta) * (n_a * n_b / n_tot)
                self.count[k] = n_tot

    def normalize(self, feats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, v in feats.items():
            arr = np.asarray(v, dtype=np.float64)
            if k not in self.dims or self.count.get(k, 0) < 2:
                out[k] = arr
                continue
            var = np.maximum(self.m2[k] / max(self.count[k] - 1, 1), 1e-4)
            std = np.sqrt(var)
            normed = np.clip((arr - self.mean[k]) / std, -self.clip, self.clip)
            out[k] = np.nan_to_num(normed, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "dims": dict(self.dims),
            "clip": self.clip,
            "count": dict(self.count),
            "mean": {k: v.astype(np.float32) for k, v in self.mean.items()},
            "m2": {k: v.astype(np.float32) for k, v in self.m2.items()},
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.dims = {k: int(v) for k, v in sd["dims"].items()}
        self.clip = float(sd.get("clip", self.clip))
        self.count = {k: int(v) for k, v in sd["count"].items()}
        self.mean = {k: np.asarray(v, dtype=np.float64) for k, v in sd["mean"].items()}
        self.m2 = {k: np.asarray(v, dtype=np.float64) for k, v in sd["m2"].items()}


class FeatureSpec:
    """Turns one building's (obs, metadata) into fixed-shape entity features."""

    def __init__(self, building_meta_data: dict[str, Any]) -> None:
        self.meta = building_meta_data
        self.names = [str(n) for n in building_meta_data["observation_field_names"]]
        self._index = {n: i for i, n in enumerate(self.names)}
        self._norm = building_meta_data.get("observation_normalization_metadata", {})

        self.zone_ids = sorted(
            building_meta_data.get("zone_action_indices", {}), key=_natural_key
        )
        self.ahu_ids = sorted(
            building_meta_data.get("ahu_zone_assignments", {}), key=_natural_key
        )
        self.n_zones = len(self.zone_ids)
        self.n_ahus = len(self.ahu_ids)

        # Precompute exact denormalization (mean, std) per observation slot,
        # matching StandardScoreObservationNormalizer._get_normalization_constants.
        self._denorm_params: list[tuple[float, float] | None] = (
            self._build_denorm_params()
        )
        m_obs = len(self.names)
        self._obs_mean = np.zeros(m_obs, dtype=np.float64)
        self._obs_std = np.ones(m_obs, dtype=np.float64)
        for i_obs, p_obs in enumerate(self._denorm_params):
            if p_obs is not None:
                self._obs_mean[i_obs], self._obs_std[i_obs] = p_obs

        self.zone_slots = [{
            "temp": self._idx(f"{v}_zone_air_temperature_sensor"),
            "heat": self._idx(f"{v}_zone_air_heating_temperature_setpoint_sensor"),
            "cool": self._idx(f"{v}_zone_air_cooling_temperature_setpoint_sensor"),
            "damper": self._idx(f"{v}_supply_air_damper_percentage_command"),
            "reheat": self._idx(f"{v}_reheat_valve_percentage_command"),
            "flow_sp": self._idx(f"{v}_supply_air_flowrate_setpoint"),
        } for v in self.zone_ids]

        z_key_map = (
            ("temp", "temp"),
            ("heat", "heat"),
            ("cool", "cool"),
            ("damper", "damper"),
            ("reheat", "reheat"),
            ("flow", "flow_sp"),
        )
        self._z_idx: dict[str, np.ndarray] = {}
        self._z_valid: dict[str, np.ndarray] = {}
        for out_k, slot_k in z_key_map:
            raw_idx = np.array([s[slot_k] for s in self.zone_slots], dtype=np.int64)
            self._z_valid[out_k] = (raw_idx >= 0) & (raw_idx < m_obs)
            self._z_idx[out_k] = np.where(self._z_valid[out_k], raw_idx, 0)

        # NOTE: ahu_zone_assignments is keyed by "ahu_1", while AirHandlerSystem
        # observations are named "ahs_ahu_1_<measurement>". Fall back to
        # "<ahu_id>_<measurement>" in case an unseen building uses a standalone
        # AirHandler device.
        self.ahu_slots = [{
            "temp": self._idx_ahu(a, "supply_air_temperature_sensor"),
            "temp_sp": self._idx_ahu(a, "supply_air_temperature_setpoint"),
            "sp": self._idx_ahu(a, "supply_air_static_pressure_sensor"),
            "sp_sp": self._idx_ahu(a, "supply_air_static_pressure_setpoint"),
            "flow": self._idx_ahu(a, "supply_air_flowrate_sensor"),
            "flow_sp": self._idx_ahu(a, "supply_air_flowrate_setpoint"),
            "recirc": self._idx_ahu(a, "recirculation_percentage_command"),
            "req": self._idx_ahu(a, "cooling_request_count"),
            "run": self._idx_ahu(a, "supervisor_run_command"),
            "oat": self._idx_ahu(a, "outside_air_temperature_sensor"),
        } for a in self.ahu_ids]

        self.missing_ahu_slots = [
            (i, k) for i, s in enumerate(self.ahu_slots)
            for k, v in s.items() if v < 0
        ]
        a_keys = ("temp", "temp_sp", "sp", "sp_sp", "flow", "recirc", "req", "run", "oat")
        self._a_idx: dict[str, np.ndarray] = {}
        self._a_valid: dict[str, np.ndarray] = {}
        for ak in a_keys:
            raw_idx = np.array([s[ak] for s in self.ahu_slots], dtype=np.int64)
            self._a_valid[ak] = (raw_idx >= 0) & (raw_idx < m_obs)
            self._a_idx[ak] = np.where(self._a_valid[ak], raw_idx, 0)

        self.hws = {
            "water_sp": self._idx("hws_supply_water_temperature_setpoint"),
            "water": self._idx("hws_supply_water_temperature_sensor"),
            "heat_req": self._idx("hws_heating_request_count"),
            "run": self._idx("hws_run_status"),
            "dp_sp": self._idx("hws_differential_pressure_setpoint"),
            "dp": self._idx("hws_differential_pressure_sensor"),
        }
        self.aux = {
            "comfort_now": self._idx("comfort_mode_now"),
            "comfort_soon": self._idx("comfort_mode_soon"),
            "occupants": self._idx("num_occupants"),
            "hod_sin": self._idx("hod_sin_000"),
            "hod_cos": self._idx("hod_cos_000"),
            "dow_sin": self._idx("dow_sin_000"),
            "dow_cos": self._idx("dow_cos_000"),
        }

        # zone -> ahu
        self.zone_ahu = np.zeros(self.n_zones, dtype=np.int64)
        vav_of = {z: i for i, z in enumerate(self.zone_ids)}
        for ai, ahu in enumerate(self.ahu_ids):
            for room in building_meta_data["ahu_zone_assignments"][ahu]:
                vav = room.replace("room_", "VAV_")
                if vav in vav_of:
                    self.zone_ahu[vav_of[vav]] = ai

        # Fixed dims.
        # Zone:  6 own + 2 temporal + 2 geometry + 7 parent-AHU/sibling context + N_GLOBAL
        # AHU:   9 own + 8 child-zone aggregates + N_GLOBAL
        # Plant: 6 own + 5 directional zone aggregates + N_GLOBAL
        # Summary: N_GLOBAL + 7 (zone + mean_dT_trend) + 4 (ahu/heat_req) + 3 (plant)
        self.global_dim = N_GLOBAL
        self.zone_dim = 17 + N_GLOBAL
        self.ahu_dim = 9 + 8 + N_GLOBAL
        self.plant_dim = 6 + 5 + N_GLOBAL
        self.summary_dim = N_GLOBAL + 7 + 4 + 3
        self.n_discrete = int(building_meta_data.get("n_discrete_action", self.n_ahus + 1))

        geom = extract_zone_geometry(building_meta_data)
        self.zone_area_norm = geom["area_log_norm"]
        self.zone_ext_ratio = geom["exterior_ratio"]
        self._prev_temp: np.ndarray | None = None
        self._dT_trend = np.zeros(self.n_zones, dtype=np.float64)
        self._prev_oat: float | None = None

    def reset(self) -> None:
        """Reset episode-local temporal feature buffers."""
        self._prev_temp = None
        self._dT_trend = np.zeros(self.n_zones, dtype=np.float64)
        self._prev_oat = None

    # ------------------------------------------------------------------ #
    def _build_denorm_params(self) -> list[tuple[float, float] | None]:
        """Match simulator's StandardScoreObservationNormalizer exactly.

        In ``Environment``, each device observation field name is
        ``f"{device_id}_{measurement_name}"``, and ``StandardScoreObservationNormalizer``
        checks exact membership ``measurement_name in normalization_constants``.

        Specifically:
          * VAV fields: ``device_id = "VAV_k"``, so ``measurement_name`` is bare
            (e.g. ``zone_air_temperature_sensor``,
            ``supply_air_damper_percentage_command``,
            ``reheat_valve_percentage_command`` -> normalized).
          * AirHandlerSystem fields: ``device_id = "ahs"``, so ``measurement_name``
            is ``"ahu_k_<bare>"`` (NOT in normalization_constants -> raw).
          * HotWaterSystem fields: ``device_id = "hws"``, so ``measurement_name``
            is bare (e.g. ``run_status``, ``differential_pressure_setpoint`` ->
            normalized; ``supply_water_temperature_setpoint`` -> raw).
          * Auxiliary fields (``hod_*``, ``dow_*``, ``comfort_mode_*``,
            ``num_occupants``): no device prefix, not in normalization_constants.
        """
        # Order longest device prefixes first to avoid VAV_1 matching VAV_10_.
        vav_prefixes = sorted((f"{z}_" for z in self.zone_ids), key=len, reverse=True)
        ahu_prefixes = sorted((f"{a}_" for a in self.ahu_ids), key=len, reverse=True)

        params: list[tuple[float, float] | None] = []
        for name in self.names:
            meas = self._extract_measurement_name(name, vav_prefixes, ahu_prefixes)
            c = self._norm.get(meas)
            if c is None:
                params.append(None)
                continue
            mean = float(c.get("sample_mean", 0.0))
            if "sample_std" in c:
                std = float(c["sample_std"])
            elif "sample_variance" in c:
                std = math.sqrt(max(float(c["sample_variance"]), 0.0))
            else:
                std = 1.0
            if not math.isfinite(std) or std <= 0.0:
                std = 1.0
            if not math.isfinite(mean):
                mean = 0.0
            params.append((mean, std))
        return params

    @staticmethod
    def _extract_measurement_name(
        field_name: str,
        vav_prefixes: list[str],
        ahu_prefixes: list[str],
    ) -> str:
        # Check AirHandlerSystem ("ahs_") and HotWaterSystem ("hws_") first.
        if field_name.startswith("ahs_"):
            return field_name[4:]
        if field_name.startswith("hws_"):
            return field_name[4:]
        for p in vav_prefixes:
            if field_name.startswith(p):
                return field_name[len(p):]
        # Fallback for any VAV device id not listed in zone_action_indices.
        m = re.match(r"^VAV_\d+_(.+)$", field_name)
        if m:
            return m.group(1)
        for p in ahu_prefixes:
            if field_name.startswith(p):
                return field_name[len(p):]
        return field_name

    def _idx(self, name: str) -> int:
        return self._index.get(name, -1)

    def _idx_ahu(self, ahu_id: str, measurement: str) -> int:
        i = self._index.get(f"ahs_{ahu_id}_{measurement}", -1)
        if i >= 0:
            return i
        return self._index.get(f"{ahu_id}_{measurement}", -1)

    def _v(self, obs: np.ndarray, i: int, bare: str | None = None) -> float:
        """Field value in native units via exact simulator denormalization."""
        del bare  # kept for backwards-compatible call sites
        if i < 0 or i >= obs.shape[0]:
            return 0.0
        raw = float(obs[i])
        if not math.isfinite(raw):
            return 0.0
        p = self._denorm_params[i]
        if p is not None:
            mean, std = p
            return raw * std + mean
        return raw

    def _t(self, obs: np.ndarray, i: int, bare: str | None = None) -> float:
        return (self._v(obs, i, bare) - T_REF) / T_SCALE

    # ------------------------------------------------------------------ #
    def zone_band(self, obs) -> dict[str, np.ndarray]:
        """Native-unit temperatures and each zone's comfort deadband.

        Returns Kelvin arrays ordered by ``self.zone_ids``, which is also the order
        of the action slots -- so a viewer can label a zone without re-deriving
        anything. ``cold`` is shortfall below heating setpoint (>= 0), ``hot`` is
        excess above cooling setpoint (>= 0), and ``dev`` is ``max(cold, hot)``.
        """
        obs = np.asarray(obs, dtype=np.float64).ravel()
        n = self.n_zones
        temp = np.zeros(n)
        heat = np.zeros(n)
        cool = np.zeros(n)
        for i, s in enumerate(self.zone_slots):
            temp[i] = self._v(obs, s["temp"])
            heat[i] = self._v(obs, s["heat"])
            cool[i] = self._v(obs, s["cool"])
        cold = np.maximum(0.0, heat - temp)
        hot = np.maximum(0.0, temp - cool)
        dev = np.maximum(cold, hot)
        return {
            "temp": temp,
            "heat": heat,
            "cool": cool,
            "cold": cold,
            "hot": hot,
            "dev": dev,
        }

    # ------------------------------------------------------------------ #
    def sample(self, obs) -> dict[str, Any]:
        """Every recorded channel for one step, in native units (vectorized).

        One call per step so the recorder cannot accidentally pair a temperature
        from one instant with an actuator value from another.
        """
        obs = np.asarray(obs, dtype=np.float64).ravel()
        n = obs.shape[0]
        m = len(self._obs_mean)
        if n >= m:
            raw = obs[:m]
            native = np.where(np.isfinite(raw), raw * self._obs_std + self._obs_mean, 0.0)
        else:
            native = np.zeros(m, dtype=np.float64)
            native[:n] = np.where(np.isfinite(obs), obs * self._obs_std[:n] + self._obs_mean[:n], 0.0)

        z = {k: np.where(self._z_valid[k], native[self._z_idx[k]], 0.0) for k in self._z_idx}
        a = {k: np.where(self._a_valid[k], native[self._a_idx[k]], 0.0) for k in self._a_idx}

        p = self.hws
        plant = {
            pk: (float(native[idx]) if 0 <= idx < m else 0.0)
            for pk, idx in (
                ("water", p["water"]),
                ("water_sp", p["water_sp"]),
                ("dp", p["dp"]),
                ("dp_sp", p["dp_sp"]),
                ("run", p["run"]),
                ("heat_req", p["heat_req"]),
            )
        }
        return {"zone": z, "ahu": a, "plant": plant}

    # ------------------------------------------------------------------ #
    def build(self, obs: np.ndarray, update_state: bool = True) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float64).ravel()
        a = self.aux

        oat_idx = next((s["oat"] for s in self.ahu_slots if s["oat"] >= 0), -1)
        oat_k = self._v(obs, oat_idx) if oat_idx >= 0 else T_REF
        d_oat = float(np.clip((oat_k - self._prev_oat) / 2.0, -2.0, 2.0)) if self._prev_oat is not None else 0.0

        glob = np.array([
            self._t(obs, oat_idx),
            d_oat,
            self._v(obs, a["comfort_now"]),
            self._v(obs, a["comfort_soon"]),
            min(max(self._v(obs, a["occupants"]), 0.0) / OCC_SCALE, 3.0),
            self._v(obs, a["hod_sin"]),
            self._v(obs, a["hod_cos"]),
            self._v(obs, a["dow_sin"]),
            self._v(obs, a["dow_cos"]),
        ], dtype=np.float64)

        # ---- zones: 6 own + 2 temporal + 2 geometry + N_GLOBAL ----
        zown = np.zeros((self.n_zones, 10), dtype=np.float64)
        temps = np.zeros(self.n_zones, dtype=np.float64)
        cold = np.zeros(self.n_zones, dtype=np.float64)
        hot = np.zeros(self.n_zones, dtype=np.float64)
        for i, s in enumerate(self.zone_slots):
            t = self._v(obs, s["temp"])
            temps[i] = t
            heat = self._v(obs, s["heat"])
            cool = self._v(obs, s["cool"])
            cold[i] = max(0.0, heat - t)
            hot[i] = max(0.0, t - cool)
            zown[i, :6] = [
                (t - T_REF) / T_SCALE,
                (heat - T_REF) / T_SCALE,
                (cool - T_REF) / T_SCALE,
                self._v(obs, s["damper"]),
                self._v(obs, s["reheat"]),
                self._v(obs, s["flow_sp"]) / FLOW_SCALE,
            ]
        dT_1step = np.clip(temps - self._prev_temp, -2.0, 2.0) if self._prev_temp is not None else np.zeros(self.n_zones, dtype=np.float64)
        dT_trend = np.clip(0.75 * self._dT_trend + 0.25 * dT_1step, -2.0, 2.0) if self._prev_temp is not None else np.zeros(self.n_zones, dtype=np.float64)
        zown[:, 6] = dT_1step
        zown[:, 7] = dT_trend
        zown[:, 8] = self.zone_area_norm
        zown[:, 9] = self.zone_ext_ratio

        if update_state:
            self._prev_temp = temps.copy()
            self._dT_trend = dT_trend.copy()
            self._prev_oat = oat_k
        dev = np.maximum(cold, hot)

        # ---- ahus: 9 own + 8 child-zone aggregates ----
        aown = np.zeros((self.n_ahus, 17), dtype=np.float64)
        for i, s in enumerate(self.ahu_slots):
            aown[i, :9] = [
                self._t(obs, s["temp"]),
                self._t(obs, s["temp_sp"]),
                self._v(obs, s["sp"]) / P_SCALE,
                self._v(obs, s["sp_sp"]) / P_SCALE,
                self._v(obs, s["flow"]) / FLOW_SCALE,
                self._v(obs, s["flow_sp"]) / FLOW_SCALE,
                self._v(obs, s["recirc"]),
                min(max(self._v(obs, s["req"]), 0.0) / REQ_SCALE, 3.0),
                self._v(obs, s["run"]),
            ]
            sel = self.zone_ahu == i
            if sel.any():
                aown[i, 9:17] = [
                    cold[sel].mean() / DEV_SCALE,
                    cold[sel].max() / DEV_SCALE,
                    hot[sel].mean() / DEV_SCALE,
                    hot[sel].max() / DEV_SCALE,
                    float((dev[sel] > 0.0).mean()),
                    float(sel.sum()) / 40.0,
                    float(dT_trend[sel].mean()),
                    float(self.zone_ext_ratio[sel].mean()),
                ]

        # ---- zone parent-AHU & sibling-zone context (7 dims) ----
        zctx = np.zeros((self.n_zones, 7), dtype=np.float64)
        if self.n_ahus > 0 and self.n_zones > 0:
            ai_idx = np.clip(self.zone_ahu, 0, self.n_ahus - 1)
            zctx = aown[ai_idx][:, [0, 1, 2, 8, 9, 11, 13]]

        # ---- plant: 6 own + 5 directional zone aggregates ----
        h = self.hws
        mean_cold = float(cold.mean() / DEV_SCALE) if self.n_zones else 0.0
        max_cold = float(cold.max() / DEV_SCALE) if self.n_zones else 0.0
        mean_hot = float(hot.mean() / DEV_SCALE) if self.n_zones else 0.0
        max_hot = float(hot.max() / DEV_SCALE) if self.n_zones else 0.0
        frac_out = float((dev > 0.0).mean()) if self.n_zones else 0.0
        pown = np.array([[
            (self._v(obs, h["water_sp"]) - WATER_REF) / WATER_SCALE,
            (self._v(obs, h["water"]) - WATER_REF) / WATER_SCALE,
            min(max(self._v(obs, h["heat_req"]), 0.0) / REQ_SCALE, 3.0),
            self._v(obs, h["run"]),
            self._v(obs, h["dp_sp"]) / DP_SCALE,
            self._v(obs, h["dp"]) / DP_SCALE,
            mean_cold, max_cold, mean_hot, max_hot, frac_out,
        ]], dtype=np.float64)

        zone = np.concatenate([zown, zctx, np.repeat(glob[None, :], self.n_zones, 0)], axis=1)
        ahu = np.concatenate([aown, np.repeat(glob[None, :], self.n_ahus, 0)], axis=1)
        plant = np.concatenate([pown, glob[None, :]], axis=1)

        mean_dT_trend = float(dT_trend.mean()) if self.n_zones else 0.0
        summary = np.concatenate([
            glob,
            np.array([mean_cold, max_cold, mean_hot, max_hot, frac_out,
                      float(self.n_zones) / 40.0, mean_dT_trend]),
            np.array([
                float(aown[:, 9].mean()) if self.n_ahus else 0.0,
                float(aown[:, 11].mean()) if self.n_ahus else 0.0,
                float(aown[:, 2].mean()) if self.n_ahus else 0.0,
                float(pown[0, 2]),
            ]),
            np.array([float(pown[0, 0]), float(pown[0, 1]), float(pown[0, 3])]),
        ])
        return {
            "zone": np.nan_to_num(zone, nan=0.0, posinf=0.0, neginf=0.0),
            "ahu": np.nan_to_num(ahu, nan=0.0, posinf=0.0, neginf=0.0),
            "plant": np.nan_to_num(plant, nan=0.0, posinf=0.0, neginf=0.0),
            "summary": np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0),
        }
