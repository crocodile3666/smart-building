"""Push the training notebook to Kaggle as a kernel and (optionally) start a run.

Uses the legacy REST endpoint ``POST /api/v1/kernels/push`` with plain urllib, so
the `kaggle` package does not need to be installed. Credentials are read from
``~/.kaggle/kaggle.json`` (the standard `username`/`key` pair).

Why this exists rather than `kaggle kernels push`: installing the client needs
`requests` + `kagglesdk`, and pip is unreliable on this host. The REST schema is
simple enough to drive directly.

    # smoke run first -- proves the notebook works on Kaggle before spending 5 h
    python tools/kaggle_push.py --steps 20000 --windows 1 --eval-every 5

    # then the real thing
    python tools/kaggle_push.py --steps 1000000 --windows 3 --eval-every 25

    # check on it
    python tools/kaggle_push.py --status
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "ppo_train.ipynb"
COMPETITION = "neurips-2026-smart-buildings"
API = "https://www.kaggle.com/api/v1"


def credentials() -> tuple[str, str]:
    p = Path.home() / ".kaggle" / "kaggle.json"
    if not p.is_file():
        sys.exit(f"missing {p} -- create one at kaggle.com -> Account -> Create API Token")
    d = json.loads(p.read_text())
    return d["username"], d["key"]


def auth_header(user: str, key: str) -> dict[str, str]:
    return {
        "Authorization": "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode(),
        "Accept": "application/json",
        "User-Agent": "dsh-kaggle-push",
    }


def prepare_notebook_text(notebook: Path, steps: int | None, windows: int | None,
                          eval_every: int | None, save_every: int | None,
                          workers: int | None) -> str:
    """Return the notebook JSON as the single string the API expects.

    Two transformations the server requires: every cell's ``source`` must be one
    string rather than a list, and outputs must be stripped.
    """
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    overrides = {
        "TOTAL_STEPS": steps, "WORKERS": workers, "TRAIN_WINDOWS": windows,
        "HOLDOUT_WINDOWS": windows, "EVAL_EVERY": eval_every,
        "SAVE_EVERY": save_every,
    }
    applied = {}
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        if cell["cell_type"] == "code":
            for name, value in overrides.items():
                if value is None:
                    continue
                new_src, n = re.subn(rf"^(\s*{name}\s*=\s*)\S+", rf"\g<1>{value}",
                                     src, flags=re.M)
                if n:
                    src = new_src
                    applied[name] = value
            cell["outputs"] = []
            cell["execution_count"] = None
        cell["source"] = src
    print("parameter overrides:", applied or "none (using notebook defaults)")
    return json.dumps(nb)


def push(slug: str, title: str, text: str, run: bool = True,
         enable_internet: bool = True, enable_gpu: bool = False,
         datasets: list[str] | None = None, machine_shape: str | None = None) -> dict:
    user, key = credentials()
    payload = {
        "slug": slug if "/" in slug else f"{user}/{slug}",
        "newTitle": title,
        "text": text,
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": enable_gpu,
        "enableTpu": False,
        "enableInternet": enable_internet,
        "datasetDataSources": list(datasets or []),
        "competitionDataSources": [COMPETITION],
        "kernelDataSources": [],
        "categoryIds": [],
    }
    if machine_shape:
        payload["machineShape"] = machine_shape
    net = "internet on" if enable_internet else "internet off"
    hw = f"GPU({machine_shape})" if (enable_gpu and machine_shape) else ("GPU" if enable_gpu else "CPU")
    print(f"pushing {len(json.dumps(payload))/1024:.0f} KiB -> {payload['slug']} (private, {hw}, {net}, datasets={payload['datasetDataSources']})")

    def _send(pl: dict) -> dict:
        body = json.dumps(pl).encode()
        req = urllib.request.Request(f"{API}/kernels/push", data=body, method="POST",
                                     headers={**auth_header(user, key),
                                              "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read() or b"{}")
            print(f"status {r.status}")
            return out

    try:
        return _send(payload)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        if e.code == 400 and machine_shape and "machineShape" in detail:
            print(f"note: server rejected machineShape={machine_shape} ({detail[:200]}); retrying without machineShape...")
            payload.pop("machineShape", None)
            try:
                return _send(payload)
            except urllib.error.HTTPError as e2:
                sys.exit(f"push failed ({e2.code}): {e2.read().decode(errors='replace')[:800]}")
        sys.exit(f"push failed ({e.code}): {detail[:800]}")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"push failed: {type(e).__name__}: {e}")


def status(slug: str) -> dict:
    user, key = credentials()
    if "/" in slug:
        u, kslug = slug.split("/", 1)
    else:
        u, kslug = user, slug
    req = urllib.request.Request(f"{API}/kernels/status?userName={u}&kernelSlug={kslug}",
                                 headers=auth_header(u, key))
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out = json.loads(r.read())
            out.setdefault("ref", f"{u}/{kslug}")
            return out
    except urllib.error.HTTPError as e:
        sys.exit(f"status failed ({e.code}): {e.read().decode(errors='replace')[:400]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", default=None, help="default <user>/smart-buildings-ppo")
    ap.add_argument("--title", default="Smart Buildings PPO train (5-day slices)")
    ap.add_argument("--notebook", type=Path, default=NOTEBOOK,
                    help="notebook path to push (default: notebooks/ppo_train.ipynb)")
    ap.add_argument("--internet-off", action="store_true",
                    help="set enableInternet=False (required for submission notebooks)")
    ap.add_argument("--gpu", action="store_true", help="set enableGpu=True")
    ap.add_argument("--machine-shape", default=None, help="optional Kaggle machineShape, e.g. NvidiaTeslaT4")
    ap.add_argument("--dataset", action="append", default=[],
                    help="attach Kaggle dataset slug (<user>/<dataset>), repeatable")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--windows", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--status", action="store_true", help="only print the kernel status")
    ap.add_argument("--wait", type=int, default=0,
                    help="poll the status every N seconds until it leaves 'queued'/'running'")
    a = ap.parse_args(argv)

    user, _ = credentials()
    slug = a.slug or f"{user}/smart-buildings-ppo"

    if a.status:
        st = status(slug)
        print(json.dumps({k: st.get(k) for k in
                          ("ref", "title", "status", "lastRunTime", "totalSecondsRun",
                           "failureMessage", "isPrivate")}, indent=2))
        if a.wait:
            while True:
                st = status(slug)
                s = (st.get("status") or "").lower()
                if s not in ("queued", "running"):
                    print("finished:", s, st.get("failureMessage") or "")
                    break
                time.sleep(a.wait)
        return 0

    text = prepare_notebook_text(a.notebook, a.steps, a.windows, a.eval_every,
                                 a.save_every, a.workers)
    out = push(slug, a.title, text, enable_internet=not a.internet_off,
               enable_gpu=a.gpu, datasets=a.dataset, machine_shape=a.machine_shape)
    print(json.dumps(out, indent=2)[:800])
    print(f"\nwatch it at https://www.kaggle.com/code/{slug}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
