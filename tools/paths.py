"""One place that decides where the project lives.

Everything else imports from here, so the same code runs from
``D:\\smart-building`` on Windows and from ``/kaggle/working`` in a Kaggle
notebook without edits.

Resolution:

====================  ======================================================
ROOT                  ``$SMARTB_ROOT``, else the parent of this file's dir
KIT                   ``$SMARTB_KIT``, else ``ROOT/kit``, else the Kaggle
                      competition data mount
TRAIN_DATA            ``$SMARTB_TRAIN_DATA``, else ``ROOT/train_data``
CHECKPOINTS           ``$SMARTB_CHECKPOINTS``, else ``ROOT/checkpoints``
====================  ======================================================
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # .../tools
ROOT = Path(os.environ.get("SMARTB_ROOT") or _HERE.parent)

#: Where an attached Kaggle competition dataset lands. The competition zip has
#: ``smart_buildings/`` and ``kaggle_evaluation/`` at its top level.
KAGGLE_MOUNTS = (
    Path("/kaggle/input/neurips-2026-smart-buildings"),
    Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
    Path("/kaggle/input/smart-buildings-kit"),
    Path("/kaggle/input/smart-buildings"),
)


def _has_simulator(cand: Path) -> bool:
    return (cand / "smart_buildings").is_dir()


def _resolve_kit() -> Path:
    env = os.environ.get("SMARTB_KIT")
    if env:
        cand = Path(env)
        if _has_simulator(cand):
            return cand
    local = ROOT / "kit"
    if _has_simulator(local):
        return local
    for mount in KAGGLE_MOUNTS:
        if _has_simulator(mount):
            return mount
    # Do not trust the mount name: on Kaggle the competition data appears under
    # /kaggle/input/<slug> or /kaggle/input/competitions/<slug>, and the slug is
    # not always what you expect. Look for any attached dataset that actually
    # contains the simulator.
    import glob

    for pattern in ("/kaggle/input/*/smart_buildings",
                    "/kaggle/input/*/*/smart_buildings",
                    "/kaggle/input/*/*/*/smart_buildings"):
        for hit in sorted(glob.glob(pattern)):
            cand = Path(hit).parent
            if (cand / "smart_buildings" / "evaluate.py").is_file():
                return cand
    return Path(env) if env else local


KIT = _resolve_kit()
SCENARIOS = KIT / "smart_buildings" / "training_scenarios"
TRAIN_DATA = Path(os.environ.get("SMARTB_TRAIN_DATA") or (ROOT / "train_data"))
CHECKPOINTS = Path(os.environ.get("SMARTB_CHECKPOINTS") or (ROOT / "checkpoints"))


def add_to_sys_path() -> None:
    """Make both ``tools`` and ``smart_buildings`` importable."""
    for p in (str(ROOT), str(KIT)):
        if p not in sys.path:
            sys.path.insert(0, p)


def describe() -> str:
    return (f"ROOT={ROOT}\nKIT={KIT} (exists={KIT.is_dir()})\n"
            f"TRAIN_DATA={TRAIN_DATA}\nCHECKPOINTS={CHECKPOINTS}")


if __name__ == "__main__":
    print(describe())
