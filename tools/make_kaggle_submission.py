"""Generate the offline Kaggle *submission* notebook.

The competition is a code competition: the thing you submit is a notebook that
serves a ``Policy`` to Kaggle's gateway, which then runs it on the hidden
buildings with **no internet**. This is not the training notebook; the training
notebooks need internet and never serve anything.

    python tools/make_kaggle_submission.py            # writes notebooks/kaggle_submission.ipynb
    python tools/make_kaggle_submission.py --emit-py  # ...and notebooks/kaggle_submission.py

The notebook is self-contained: a base64 zip of the three runtime modules
(``features``, ``rules``, ``residual_policy``) is embedded, so nothing needs to be
uploaded and nothing is pip-installed.

By default it serves the rule base (``smart_rule``). To serve a trained residual
instead, attach the checkpoint as a Kaggle Dataset and set ``USE_RESIDUAL_CKPT``
(optionally with an explicit ``CKPT_PATH``) in the knobs cell. If the checkpoint
cannot be loaded the notebook falls back to the rule base rather than failing.

Safety, because the real run reports almost nothing on failure:

* the policy is built in ``__init__`` (first turn allows 15 minutes), never in
  ``get_action`` (60 seconds per turn);
* checkpoint weights are cached at module level, so they load once, not once per
  scenario;
* every action is scrubbed of NaN (the simulator's bounds check lets NaN through),
  clipped to the action spec, and forced to the exact shape and dtype; if the
  policy ever raises, the last valid action is repeated instead of crashing.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_submission.ipynb"
OUT_PY = ROOT / "notebooks" / "kaggle_submission.py"
RUNTIME_MODULES = ("thermal_predictor.py", "smart_mpc.py", "hl_rl_policy.py", "features.py", "rules.py", "residual_policy.py")


def runtime_blob(embed_ckpt: Path | None = None, embed_hl_npz: Path | None = None) -> str:
    """Base64 zip of the runtime modules (and optional slim inference checkpoint)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in RUNTIME_MODULES:
            z.write(ROOT / "tools" / name, arcname=f"tools/{name}")
        if embed_hl_npz is not None:
            z.write(embed_hl_npz, arcname="model/hl_weights.npz")
        if embed_ckpt is not None:
            import torch

            ck = torch.load(embed_ckpt, map_location="cpu", weights_only=False)
            slim = {
                "nets": ck["nets"],
                "cfg": ck.get("cfg") or {},
                "obs_norm": ck.get("obs_norm"),
                "predict_zone_dynamics": bool(ck.get("predict_zone_dynamics", False)),
            }
            mbuf = io.BytesIO()
            torch.save(slim, mbuf)
            z.writestr("model/residual.pt", mbuf.getvalue())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


INTRO = '''
# Smart Buildings - offline submission

Serves a `Policy` to the Smart Buildings gateway. **Internet must be off.**

* Default policy: `SmartRulePolicy` (occupancy-aware, worst-zone, anti-airflow-starvation).
* Optional: a trained residual checkpoint attached as a Dataset (see the knobs cell).

Nothing here is trained or installed; the runtime modules are embedded below.
'''

KNOBS = '''
# ---- knobs -----------------------------------------------------------------
RULE_NAME = "smart_mpc"         # "smart_mpc" | "smart_rule" | "boost_cold" | "pid_water"
USE_HL_NPZ = __USE_HL__         # True: serve HierarchicalMPCPolicy (pure NumPy HL-RL on SmartMPC v8.0)
USE_RESIDUAL_CKPT = __USE_CKPT__       # True: serve the residual checkpoint on top of its base
CKPT_PATH = None                # explicit path to a .pt; None = embedded or first *.pt under /kaggle/input
'''

UNPACK = '''
import base64, io, os, sys, tempfile, zipfile
from pathlib import Path

WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() \\
    else Path(tempfile.gettempdir())
SB_INFER = WORK / "sb_infer"
SB_INFER.mkdir(parents=True, exist_ok=True)

RUNTIME_B64 = """__BLOB__"""
with zipfile.ZipFile(io.BytesIO(base64.b64decode(RUNTIME_B64))) as z:
    z.extractall(SB_INFER)
sys.path.insert(0, str(SB_INFER))
print("runtime modules:", sorted(p.name for p in (SB_INFER / "tools").glob("*.py")))
'''

DISCOVER = '''
import glob

def _has_kit(p: Path) -> bool:
    return ((p / "smart_buildings").is_dir()
            and (p / "kaggle_evaluation" / "smart_buildings_inference_server.py").is_file())

def find_comp_data() -> Path:
    cands = []
    if os.environ.get("SMARTB_KIT"):
        cands.append(Path(os.environ["SMARTB_KIT"]))
    cands += [Path("/kaggle/input/neurips-2026-smart-buildings"),
              Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
              Path.cwd() / "kit"]
    for c in cands:
        if _has_kit(c):
            return c
    for pattern in ("/kaggle/input/*", "/kaggle/input/*/*", "/kaggle/input/*/*/*"):
        for hit in sorted(glob.glob(pattern)):
            if _has_kit(Path(hit)):
                return Path(hit)
    raise FileNotFoundError(
        "competition data (smart_buildings/ + kaggle_evaluation/) not found; "
        "add the competition as an input in the Data panel")

COMP_DATA = find_comp_data()
for p in (COMP_DATA, COMP_DATA / "kaggle_evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
print("competition data:", COMP_DATA)

from kaggle_evaluation import smart_buildings_inference_server as sbs
import numpy as np
'''

POLICY = '''
# Weights are cached at module level: the policy object is rebuilt for every
# scenario (30 times), the weights must not be.
_NETS = None
_CKPT_CFG = {}
_OBS_NORM = None
_CKPT_TRIED = False


def _find_ckpt():
    if CKPT_PATH:
        return CKPT_PATH
    embedded = SB_INFER / "model" / "residual.pt"
    if embedded.is_file():
        return str(embedded)
    for pattern in ("/kaggle/input/*/*.pt", "/kaggle/input/*/*/*.pt"):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[0]
    return None


def _load_nets_once():
    """Load the residual checkpoint at most once. None means: serve the rules."""
    global _NETS, _CKPT_CFG, _OBS_NORM, _CKPT_TRIED
    if _CKPT_TRIED:
        return _NETS
    _CKPT_TRIED = True
    path = _find_ckpt()
    if not path:
        print("no checkpoint found -> serving the rule base")
        return None
    try:
        import torch
        from tools.features import N_GLOBAL, RunningNorm  # noqa: F401  (fails early if mismatched)
        from tools.residual_policy import ResidualNets

        torch.set_num_threads(1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck.get("cfg") or {}
        sd = ck["nets"]
        zone_dim = sd["zone_trunk.0.weight"].shape[1] if "zone_trunk.0.weight" in sd else sd["zone.0.weight"].shape[1]
        pred_zdyn = ("zone_dyn_head.0.weight" in sd) or (float(cfg.get("zone_dyn_coef", 0.0)) > 0.0)
        nets = ResidualNets(
            zone_dim=zone_dim,
            ahu_dim=sd["ahu.0.weight"].shape[1],
            plant_dim=sd["plant.0.weight"].shape[1],
            summary_dim=sd["summary_trunk.0.weight"].shape[1],
            hidden=int(cfg.get("hidden", 128)),
            predict_summary=float(cfg.get("pred_coef", 0.0)) > 0.0,
            predict_zone_dynamics=pred_zdyn)
        nets.load_state_dict(sd)
        nets.eval()
        obs_norm = None
        if ck.get("obs_norm") is not None:
            obs_norm = RunningNorm(ck["obs_norm"]["dims"])
            obs_norm.load_state_dict(ck["obs_norm"])
        _NETS, _CKPT_CFG, _OBS_NORM = nets, cfg, obs_norm
        print("residual checkpoint loaded:", path)
    except Exception as exc:  # noqa: BLE001 - never let a bad checkpoint sink the run
        print(f"checkpoint {path} unusable ({type(exc).__name__}: {exc}) -> rule base")
        _NETS = None
    return _NETS


class SubmissionPolicy(sbs.Policy):
    """Rule base, or the residual on top of one, with hard action safety."""

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        from tools.rules import make_base

        c_spec = action_spec["continuous_action"]
        d_spec = action_spec["discrete_action"]
        self._c_shape, self._d_shape = tuple(c_spec.shape), tuple(d_spec.shape)
        self._c_lo = np.asarray(c_spec.low, dtype=np.float64)
        self._c_hi = np.asarray(c_spec.high, dtype=np.float64)
        self._d_lo = np.asarray(d_spec.low)
        self._d_hi = np.asarray(d_spec.high)
        # A valid action to repeat if the policy ever raises: mid-range, all on.
        self._last = {"continuous_action": np.zeros(self._c_shape, dtype=np.float32),
                      "discrete_action": np.ones(self._d_shape, dtype=np.int32)}

        self._inner = None
        self._reset_fn = None
        hl_npz_path = SB_INFER / "model" / "hl_weights.npz"
        try:
            if USE_HL_NPZ and hl_npz_path.is_file():
                from tools.hl_rl_policy import HierarchicalMPCPolicy

                pol = HierarchicalMPCPolicy(
                    building_meta_data, action_spec, weights_path=hl_npz_path, macro_steps=6
                )
                pol.reset()
                self._reset_fn = pol.reset
                self._inner = pol.get_action
            else:
                nets = _load_nets_once() if USE_RESIDUAL_CKPT else None
                if nets is not None:
                    from tools.residual_policy import ResidualPolicy

                    base = make_base(_CKPT_CFG.get("base_policy", RULE_NAME), building_meta_data)
                    pol = ResidualPolicy(
                        building_meta_data, nets, base, deterministic=True,
                        mask_rule_channels=bool(_CKPT_CFG.get("mask_rule_channels", False)),
                        zone_mode=str(_CKPT_CFG.get("zone_mode", "free")),
                        obs_norm=_OBS_NORM,
                        freeze_discrete=bool(_CKPT_CFG.get("freeze_discrete", False)))
                    pol.reset()
                    self._reset_fn = pol.reset
                    self._inner = lambda obs: pol.act(obs)[0]
                else:
                    rule = make_base(RULE_NAME, building_meta_data)
                    if hasattr(rule, "reset"):
                        rule.reset()
                        self._reset_fn = rule.reset
                    self._inner = rule.get_action
        except Exception as exc:  # noqa: BLE001
            print(f"policy construction failed ({type(exc).__name__}: {exc}); repeating default")

    def reset(self):
        if self._reset_fn is not None:
            self._reset_fn()

    def _sanitise(self, a):
        cont = np.nan_to_num(np.asarray(a["continuous_action"], dtype=np.float64),
                             nan=0.0, posinf=1.0, neginf=-1.0)
        disc = np.nan_to_num(np.asarray(a["discrete_action"], dtype=np.float64),
                             nan=1.0, posinf=1.0, neginf=0.0)
        cont = np.clip(cont.reshape(self._c_shape), self._c_lo, self._c_hi)
        disc = np.clip(np.rint(disc).reshape(self._d_shape), self._d_lo, self._d_hi)
        return {"continuous_action": cont.astype(np.float32),
                "discrete_action": disc.astype(np.int32)}

    def get_action(self, obs):
        if self._inner is not None:
            try:
                self._last = self._sanitise(self._inner(np.asarray(obs)))
            except Exception as exc:  # noqa: BLE001 - a crash costs the whole run
                print(f"get_action failed ({type(exc).__name__}: {exc}); repeating last action")
        return {k: v.copy() for k, v in self._last.items()}
'''

RUN = '''
server = sbs.SmartBuildingsInferenceServer(SubmissionPolicy)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    server.run()                                           # real scoring run
else:
    server.run(competition_data_folder=str(COMP_DATA))     # local self-test
'''


def cells(embed_ckpt: Path | None = None, embed_hl_npz: Path | None = None) -> list[dict]:
    knobs = (
        KNOBS.replace("__USE_CKPT__", "True" if embed_ckpt is not None else "False")
        .replace("__USE_HL__", "True" if embed_hl_npz is not None else "False")
    )
    return [
        md(INTRO),
        md("## 1. Knobs"), code(knobs),
        md("## 2. Runtime modules (embedded)"),
        code(UNPACK.replace("__BLOB__", runtime_blob(embed_ckpt, embed_hl_npz))),
        md("## 3. Find the competition data"), code(DISCOVER),
        md("## 4. Policy"), code(POLICY),
        md("## 5. Serve"), code(RUN),
    ]


def build(embed_ckpt: Path | None = None, embed_hl_npz: Path | None = None) -> dict:
    return {
        "cells": cells(embed_ckpt, embed_hl_npz),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def as_script(embed_ckpt: Path | None = None, embed_hl_npz: Path | None = None) -> str:
    """The code cells concatenated, for local self-tests outside Jupyter."""
    return "\n\n".join("".join(c["source"]) for c in cells(embed_ckpt, embed_hl_npz)
                       if c["cell_type"] == "code") + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emit-py", action="store_true",
                    help="also write the code cells as notebooks/kaggle_submission.py")
    ap.add_argument("--embed-ckpt", type=Path, default=None,
                    help="embed a slim inference-only .pt inside the notebook zip")
    ap.add_argument("--embed-hl-npz", type=Path, default=None,
                    help="embed pure-NumPy HL-RL .npz weights inside the notebook zip")
    a = ap.parse_args(argv)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    nb = build(a.embed_ckpt, a.embed_hl_npz)
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KiB, {len(nb['cells'])} cells)")
    print(f"embedded modules: {list(RUNTIME_MODULES)}")
    if a.embed_ckpt is not None:
        print(f"embedded checkpoint: {a.embed_ckpt}")
    if a.embed_hl_npz is not None:
        print(f"embedded HL npz: {a.embed_hl_npz}")
    if a.emit_py:
        OUT_PY.write_text(as_script(a.embed_ckpt, a.embed_hl_npz), encoding="utf-8")
        print(f"wrote {OUT_PY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
