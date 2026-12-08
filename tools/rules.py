"""Hand-written rule bases used as the residual PPO's starting point.

``ColdBoostRule`` came out of the setpoint experiment: the stock
``PIDWaterResetPolicy`` resets the supply water temperature downward, and in
extreme cold that leaves the reheat coils short -- zones run 2-9 K below their
heating setpoint with the reheat valve already at 100%. Raising the water and
supply-air setpoints while it is genuinely cold recovers about 40% of the score
on a fairbanks winter slice.

``SmartRulePolicy`` is a low-pressure, occupancy-aware, per-zone physics
controller built from the ablation findings:

* Running AHUs enforce a 30% minimum outdoor-air floor and fan power scales as
  $P^{3/2}$, so pushing static pressure to 2000 Pa blasts extreme outside air
  into the building and dominates energy/carbon. Keeping static pressure near
  the 200-350 Pa floor (with a modest cooling boost only in extreme heat) cuts
  energy and lets the reheat coils keep up in severe cold.
* Comfort penalty is 0 when unoccupied and there is no freeze penalty, so an
  empty building (nights, weekends, US federal holidays) is turned off, with
  adaptive pre-conditioning before morning arrival on weekdays.
* Each zone's VAV damper and reheat valve modulate smoothly against its own
  comfort band, and the hot-water plant runs strictly when heating is needed.

It reads only live observations. It never replays the occupancy model or its
random seed, which the organisers have ruled out.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
try:
    from tools.features import FeatureSpec
    from tools.thermal_predictor import OnlineZoneRLS
except ImportError:
    from features import FeatureSpec
    from thermal_predictor import OnlineZoneRLS

TWO_PI = 2.0 * math.pi


class ColdBoostRule:
    """Stock water-reset PID, plus a hot-water / supply-air boost when it is cold.

    Deliberately narrow: it only overrides the water and AHU supply-air setpoints,
    so it cannot introduce a failure mode the base did not already have.
    """

    def __init__(self, building_meta_data: dict[str, Any],
                 shortfall_k: float = 0.5, oat_limit_k: float = 283.0,
                 boost_supply_temp: bool = True) -> None:
        self.base = PIDWaterResetPolicy(building_meta_data, None)
        self.fs = FeatureSpec(building_meta_data)
        self.water_idx = list(building_meta_data["water_indices"])
        self.temp_idx = list(building_meta_data["temp_indices"])
        self.oat_idx = self.fs.ahu_slots[0]["oat"] if self.fs.ahu_slots else -1
        self.shortfall_k = shortfall_k
        self.oat_limit_k = oat_limit_k
        self.boost_supply_temp = boost_supply_temp
        # diagnostics
        self.fired = 0
        self.calls = 0

    def reset(self) -> None:
        """Forget episode state (PID integrals) and diagnostics."""
        if hasattr(self.base, "reset"):
            self.base.reset()
        self.fired = 0
        self.calls = 0

    def get_action(self, obs) -> dict[str, np.ndarray]:
        a = self.base.get_action(obs)
        self.calls += 1
        cont = np.asarray(a["continuous_action"], dtype=np.float64).copy()

        band = self.fs.zone_band(obs)
        short = float((band["heat"] - band["temp"]).max())
        oat = float(self.fs._v(np.asarray(obs, dtype=np.float64).ravel(),
                               self.oat_idx))

        if short > self.shortfall_k and oat < self.oat_limit_k:
            self.fired += 1
            for i in self.water_idx:
                cont[i] = 1.0
            if self.boost_supply_temp:
                for i in self.temp_idx:
                    cont[i] = 1.0

        return {"continuous_action": cont.astype(np.float32),
                "discrete_action": np.asarray(a["discrete_action"], dtype=np.int32)}


class SmartRulePolicy:
    """Low-pressure, occupancy-aware, per-zone physics controller."""

    HOLIDAY_WAIT_H = 3.0
    DEPARTURE_MARGIN_H = 1.5
    LEAD_BASE_H = 0.20
    LEAD_PER_COLD_K = 0.20
    LEAD_PER_HOT_K = 0.12
    LEAD_MAX_H = 2.0
    MARGIN_HEAT_K = 0.25
    MARGIN_COOL_K = 0.25
    PRE_MARGIN_SCALE = 0.5
    ECON_K_PER_PA = 0.00322

    def __init__(self, building_meta_data: dict[str, Any],
                 action_spec=None, use_mpc: bool = True) -> None:
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.use_mpc = bool(use_mpc)
        self.fs = FeatureSpec(building_meta_data)
        m = building_meta_data
        self.n_cont = int(m["n_continuous_action"])
        self.n_dis = int(m["n_discrete_action"])
        self.temp_idx = list(m.get("temp_indices", []))
        self.press_idx = list(m.get("pressure_indices", []))
        self.recirc_idx = list(m.get("recirculation_indices", []))
        self.water_idx = list(m.get("water_indices", []))
        self.zone_idx = dict(m.get("zone_action_indices", {}))

        self.morning = float(m.get("morning_start_hour", 6))
        self.evening = float(m.get("evening_start_hour", 19))
        lo_c, hi_c = m.get("comfort_temp_window", (294.0, 297.0))
        self.comfort_lo, self.comfort_hi = float(lo_c), float(hi_c)

        self.supply_lo, self.supply_hi = self._bounds(
            "supply_air_temperature_setpoint", (285.0, 305.0))
        self.press_lo, self.press_hi = self._bounds(
            "static_pressure_setpoint", (0.0, 2000.0))
        self.water_lo, self.water_hi = self._bounds(
            "supply_water_temperature_setpoint", (310.0, 350.0))

        fs = self.fs
        k = fs.n_ahus
        self.k = k
        self.zone_slots_dz = [
            (self.zone_idx.get(v, {}).get("supply_air_damper_percentage_command"),
             self.zone_idx.get(v, {}).get("reheat_valve_percentage_command"))
            for v in fs.zone_ids
        ]
        self.ahu_zones = [np.flatnonzero(fs.zone_ahu == i) for i in range(k)]
        self.has_pump_press = len(self.press_idx) > k
        self.has_water = len(self.water_idx) > 0
        self.has_pump_discrete = self.n_dis > k
        self.reset()

    def reset(self) -> None:
        self._cur_day: int | None = None
        self._last_hour = 0.0
        self._saw_occupant_today = False
        self.calls = 0
        self.active_steps = 0
        self.fs.reset()
        self._rls = OnlineZoneRLS(
            self.fs.n_zones,
            zone_area=self.fs.zone_area_norm,
            zone_ext=self.fs.zone_ext_ratio,
        )
        self._last_damper = np.full(self.fs.n_zones, 0.05, dtype=np.float64)
        self._last_reheat = np.zeros(self.fs.n_zones, dtype=np.float64)
        self._last_t_sup = np.full(self.k, self.supply_hi, dtype=np.float64)

    @property
    def name(self) -> str:
        return "smart_rule" if self.use_mpc else "smart_rule_base"

    def _bounds(self, key: str, default: tuple[float, float]) -> tuple[float, float]:
        norm = self.meta.get("action_normalization_metadata", {}) or {}
        for k, v in norm.items():
            if key in str(k):
                try:
                    return float(v["min_native_value"]), float(v["max_native_value"])
                except (KeyError, TypeError, ValueError):
                    break
        return default

    @staticmethod
    def _scale(value: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return float(np.clip(2.0 * (value - lo) / (hi - lo) - 1.0, -1.0, 1.0))

    @staticmethod
    def _put(cont: np.ndarray, indices: list[int], i: int, value: float) -> None:
        if i < len(indices):
            cont[indices[i]] = value

    def _clock(self, obs: np.ndarray) -> tuple[float, int]:
        a = self.fs.aux
        if min(a["hod_sin"], a["hod_cos"], a["dow_sin"], a["dow_cos"]) < 0:
            return 12.0, 0
        ang_h = math.atan2(obs[a["hod_sin"]], obs[a["hod_cos"]]) % TWO_PI
        ang_d = math.atan2(obs[a["dow_sin"]], obs[a["dow_cos"]]) % TWO_PI
        return 24.0 * ang_h / TWO_PI, int(math.floor(7.0 * ang_d / TWO_PI + 1e-6)) % 7

    def _off_action(self) -> dict[str, np.ndarray]:
        cont = np.zeros(self.n_cont, dtype=np.float32)
        for i in range(self.k):
            self._put(cont, self.temp_idx, i, 1.0)
            self._put(cont, self.press_idx, i, -1.0)
            self._put(cont, self.recirc_idx, i, 1.0)
        if self.has_pump_press:
            cont[self.press_idx[self.k]] = -1.0
        if self.has_water:
            cont[self.water_idx[0]] = -1.0
        for d_i, r_i in self.zone_slots_dz:
            if d_i is not None:
                cont[d_i] = -1.0
            if r_i is not None:
                cont[r_i] = -1.0
        return {"continuous_action": cont,
                "discrete_action": np.zeros(self.n_dis, dtype=np.int32)}

    def _outside_air(self, obs: np.ndarray, ahu: int | None = None,
                     fallback: float = 295.0) -> float:
        slots = self.fs.ahu_slots
        if ahu is not None and ahu < len(slots) and slots[ahu]["oat"] >= 0:
            v = self.fs._v(obs, slots[ahu]["oat"])
            return v if math.isfinite(v) and v > 150.0 else fallback
        for s in slots:
            if s["oat"] >= 0:
                v = self.fs._v(obs, s["oat"])
                if math.isfinite(v) and v > 150.0:
                    return v
        return fallback

    def get_action(self, obs) -> dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float64).ravel()
        self.calls += 1
        fs = self.fs
        if fs.n_zones == 0:
            return self._off_action()

        hour, day = self._clock(obs)
        a = fs.aux
        comfort_now = (fs._v(obs, a["comfort_now"]) > 0.5) if a["comfort_now"] >= 0 else True
        comfort_soon = (fs._v(obs, a["comfort_soon"]) > 0.5) if a["comfort_soon"] >= 0 else False
        occupied = (fs._v(obs, a["occupants"]) > 0.5) if a["occupants"] >= 0 else False

        if self._cur_day is None or day != self._cur_day or hour < self._last_hour - 12.0:
            self._cur_day = day
            self._saw_occupant_today = False
        self._last_hour = hour
        if occupied:
            self._saw_occupant_today = True

        band = fs.zone_band(obs)
        temp = band["temp"]
        oat_bldg = self._outside_air(obs)
        prev_t_sup = float(self._last_t_sup.mean()) if self.k > 0 else float(temp.mean())
        self._rls.update(temp, oat_bldg, prev_t_sup, self._last_damper, self._last_reheat)

        holiday_release = (comfort_now and not self._saw_occupant_today
                           and hour >= self.morning + self.HOLIDAY_WAIT_H)
        post_departure = (comfort_now and self._saw_occupant_today and not occupied
                          and hour >= self.evening - self.DEPARTURE_MARGIN_H)

        pre_window = False
        if not comfort_now and not occupied and day < 5:
            pre_cold = max(0.0, self.comfort_lo - float(temp.min()))
            pre_hot = max(0.0, float(temp.max()) - self.comfort_hi)
            lead = min(self.LEAD_MAX_H,
                       self.LEAD_BASE_H + self.LEAD_PER_COLD_K * pre_cold
                       + self.LEAD_PER_HOT_K * pre_hot)
            if self.use_mpc and self._rls.n_updates >= 3 and pre_cold > 0.2:
                lead_rls = self._rls.estimate_preheat_hours(
                    temp,
                    np.full(fs.n_zones, self.comfort_lo),
                    oat_bldg,
                    t_sup_heat=self.supply_hi,
                    max_hours=self.LEAD_MAX_H,
                )
                lead = min(self.LEAD_MAX_H, 0.5 * lead + 0.5 * lead_rls)
            time_to_start = self.morning - hour
            if 0.0 < time_to_start <= lead:
                pre_window = True
            elif comfort_soon and (pre_cold > 0.3 or pre_hot > 0.3):
                pre_window = True

        active = occupied or pre_window or (
            comfort_now and not holiday_release and not post_departure)
        if not active:
            self._last_damper.fill(0.05)
            self._last_reheat.fill(0.0)
            self._last_t_sup.fill(float(temp.mean()))
            return self._off_action()
        self.active_steps += 1

        # ---- target band per zone ----------------------------------------
        if comfort_now or occupied:
            lo = band["heat"].copy()
            hi = band["cool"].copy()
            bad = ~np.isfinite(lo) | ~np.isfinite(hi) | (hi - lo < 0.1)
            lo[bad], hi[bad] = self.comfort_lo, self.comfort_hi
            m_scale = 1.0
        else:
            lo = np.full(fs.n_zones, self.comfort_lo)
            hi = np.full(fs.n_zones, self.comfort_hi)
            m_scale = self.PRE_MARGIN_SCALE

        width = hi - lo
        lo_t = lo + np.minimum(self.MARGIN_HEAT_K * m_scale, 0.25 * width)
        hi_t = hi - np.minimum(self.MARGIN_COOL_K * m_scale, 0.25 * width)
        cold = np.maximum(0.0, lo_t - temp)
        hot = np.maximum(0.0, temp - hi_t)
        if self.use_mpc and self._rls.n_updates >= 3:
            t_free = self._rls.predict_free_drift(temp, oat_bldg, steps=2)
            t_eff = 0.70 * temp + 0.30 * t_free
            cold_vav = np.maximum(0.0, lo_t - t_eff)
            hot_vav = np.maximum(0.0, t_eff - hi_t)
        else:
            cold_vav = cold
            hot_vav = hot

        cont = np.zeros(self.n_cont, dtype=np.float32)
        disc = np.zeros(self.n_dis, dtype=np.int32)

        ahu_on = np.zeros(self.k, dtype=bool)
        run_cold_max = 0.0
        run_cold_sum = 0.0
        run_zones = 0
        for i in range(self.k):
            sel = self.ahu_zones[i]
            if sel.size == 0:
                self._put(cont, self.temp_idx, i, 1.0)
                self._put(cont, self.press_idx, i, -1.0)
                self._put(cont, self.recirc_idx, i, 1.0)
                continue
            max_cold = float(cold[sel].max())
            max_hot = float(hot[sel].max())
            mean_hot = float(hot[sel].mean())
            if max_cold <= 0.0 and max_hot <= 0.0:
                self._put(cont, self.temp_idx, i, 1.0)
                self._put(cont, self.press_idx, i, -1.0)
                self._put(cont, self.recirc_idx, i, 1.0)
                self._last_t_sup[i] = float(temp[sel].mean())
                continue

            ahu_on[i] = True
            if i < len(disc):
                disc[i] = 1

            # Static pressure: keep strictly low (200-250 Pa) during heating so
            # we don't blast freezing outdoor air or overshoot small rooms; allow
            # modest airflow (200-450 Pa) when cooling is needed.
            if max_hot > 0.0:
                p_pa = 200.0 + 250.0 * float(np.clip(max_hot / 3.0, 0.0, 1.0))
            else:
                p_pa = 200.0 + 50.0 * float(np.clip(max_cold / 4.0, 0.0, 1.0))

            # Supply-air setpoint: decisive cooling when hot; warm (+1) in
            # heating-only so the chiller draws zero electricity.
            if max_hot > 0.0:
                t_sp = 293.0 - 6.0 * max(mean_hot, 0.7 * max_hot)
                if max_cold > 0.5 and max_hot < 2.0:
                    t_sp = max(t_sp, 288.0)
                t_sp = float(np.clip(t_sp, self.supply_lo, 294.0))
            else:
                t_sp = self.supply_hi

            if self.use_mpc and self._rls.n_updates >= 3:
                p_pa, t_sp = self._rls.select_ahu_mpc(
                    temp[sel], lo_t[sel], hi_t[sel], oat_bldg,
                    occ=bool(comfort_now or occupied),
                    base_p_pa=p_pa, base_t_sp=t_sp, horizon=4,
                    zone_idx=sel,
                )
            self._last_t_sup[i] = t_sp
            self._put(cont, self.press_idx, i,
                      self._scale(p_pa, self.press_lo, self.press_hi))
            self._put(cont, self.temp_idx, i,
                      self._scale(t_sp, self.supply_lo, self.supply_hi))

            # Economiser: only while cooling, only when saving beats exhaust fan.
            recirc = 1.0
            if max_hot > 0.0:
                ret = float(temp[sel].mean())
                oat_i = self._outside_air(obs, i, fallback=oat_bldg)
                breakeven = max(p_pa, 200.0) * self.ECON_K_PER_PA
                if oat_i < ret - breakeven and ret > t_sp:
                    f = (ret - t_sp) / (ret - oat_i)
                    recirc = 2.0 * float(np.clip(1.0 - f, 0.0, 1.0)) - 1.0
            self._put(cont, self.recirc_idx, i, recirc)

            if max_cold > 0.0:
                run_cold_max = max(run_cold_max, max_cold)
            run_cold_sum += float(cold[sel].sum())
            run_zones += int(sel.size)

        # ---- VAV boxes: gentle heating (no small-room oscillation), decisive cooling
        for zi, (d_i, r_i) in enumerate(self.zone_slots_dz):
            ai = int(fs.zone_ahu[zi])
            if ai >= self.k or not ahu_on[ai]:
                if d_i is not None:
                    cont[d_i] = -1.0
                if r_i is not None:
                    cont[r_i] = -1.0
                self._last_damper[zi] = 0.05
                self._last_reheat[zi] = 0.0
                continue
            if cold_vav[zi] > 0.0:
                reheat = float(np.clip(cold_vav[zi] / 2.5, 0.0, 1.0))
                damper = float(np.clip(cold_vav[zi] / 4.0, 0.0, 1.0))
            elif hot_vav[zi] > 0.0:
                reheat = 0.0
                damper = float(np.clip(hot_vav[zi] / 1.5, 0.0, 1.0))
            else:
                reheat = 0.0
                damper = 0.0
            self._last_damper[zi] = max(damper, 0.05)
            self._last_reheat[zi] = reheat
            if d_i is not None:
                cont[d_i] = 2.0 * damper - 1.0
            if r_i is not None:
                cont[r_i] = 2.0 * reheat - 1.0

        # ---- hot water plant (strictly heat-only) --------------------------
        any_heating = run_cold_max > 0.0
        mean_cold = run_cold_sum / run_zones if run_zones else 0.0
        if self.has_water:
            cont[self.water_idx[0]] = -1.0
        if self.has_pump_press:
            cont[self.press_idx[self.k]] = -1.0
        if any_heating:
            if self.has_pump_discrete:
                disc[self.k] = 1
            w_frac = float(np.clip(max(run_cold_max / 2.5, mean_cold / 1.2), 0.0, 1.0))
            if oat_bldg < 280.0 and run_cold_max > 0.8:
                w_frac = max(w_frac, 0.9)
                if run_cold_max > 1.8:
                    w_frac = 1.0
            if self.has_water:
                cont[self.water_idx[0]] = 2.0 * w_frac - 1.0
            if self.has_pump_press:
                dp_frac = float(np.clip(0.20 + 0.80 * w_frac, 0.20, 1.0))
                cont[self.press_idx[self.k]] = 2.0 * dp_frac - 1.0

        cont = np.nan_to_num(cont, nan=0.0, posinf=1.0, neginf=-1.0)
        return {"continuous_action": np.clip(cont, -1.0, 1.0).astype(np.float32),
                "discrete_action": np.clip(disc, 0, 1).astype(np.int32)}


def make_base(name: str, building_meta_data: dict[str, Any]):
    """Resolve a base policy name to an instance."""
    if name == "boost_cold":
        return ColdBoostRule(building_meta_data)
    if name == "smart_rule":
        return SmartRulePolicy(building_meta_data, None, use_mpc=True)
    if name == "smart_rule_base":
        return SmartRulePolicy(building_meta_data, None, use_mpc=False)
    if name == "smart_mpc":
        try:
            from tools.smart_mpc import SmartMPCPolicy
        except ImportError:
            from smart_mpc import SmartMPCPolicy
        return SmartMPCPolicy(building_meta_data, None)
    from smart_buildings.baselines.all_off import AllOffPolicy
    from smart_buildings.baselines.fixed_setpoint import FixedSetpointPolicy
    from smart_buildings.baselines.pid import PIDPolicy

    table = {"pid_water": PIDWaterResetPolicy, "pid": PIDPolicy,
             "fixed_setpoint": FixedSetpointPolicy, "all_off": AllOffPolicy}
    if name not in table:
        raise ValueError(f"unknown base policy {name!r}; "
                         f"choose from {sorted([*table, 'boost_cold', 'smart_rule'])}")
    return table[name](building_meta_data, None)
