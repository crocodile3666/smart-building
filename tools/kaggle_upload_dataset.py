"""Upload files to a Private Kaggle Dataset via plain urllib (no kaggle/requests needed)."""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://www.kaggle.com/api/v1"


def credentials() -> tuple[str, str]:
    p = Path.home() / ".kaggle" / "kaggle.json"
    if not p.is_file():
        sys.exit(f"missing {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["username"], d["key"]


def auth_header(user: str, key: str) -> dict[str, str]:
    return {
        "Authorization": "Basic " + base64.b64encode(f"{user}:{key}".encode()).decode(),
        "Accept": "application/json",
        "User-Agent": "dsh-kaggle-dataset-upload",
    }


def _json_req(url: str, method: str, headers: dict[str, str], body: dict | None = None, timeout: int = 120) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = dict(headers)
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", errors="replace")
            return r.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        return e.code, {"error": detail}


def upload_blob(path: Path, user: str, key: str) -> str:
    st = path.stat()
    size = int(st.st_size)
    mtime = int(st.st_mtime)
    print(f"Uploading {path.name} ({size / (1024 * 1024):.2f} MiB)...", flush=True)
    code, resp = _json_req(
        f"{API}/blobs/upload",
        "POST",
        auth_header(user, key),
        {"type": "DATASET", "name": path.name, "contentLength": size, "lastModifiedEpochSeconds": mtime},
    )
    if code not in (200, 201) or "createUrl" not in resp:
        sys.exit(f"blobs/upload failed ({code}): {resp}")

    put_url = resp["createUrl"]
    token = resp["token"]
    with open(path, "rb") as f:
        data = f.read()
    req = urllib.request.Request(
        put_url,
        data=data,
        method="PUT",
        headers={"Content-Length": str(len(data)), "Content-Type": "application/octet-stream"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        if r.status not in (200, 201):
            sys.exit(f"GCS PUT failed ({r.status})")
    print(f"  uploaded {path.name} -> token={token[:16]}...", flush=True)
    return token


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, help="Dataset slug (without username)")
    ap.add_argument("--title", required=True, help="Dataset title")
    ap.add_argument("--notes", default="Automated upload of Hetero-SHAC 30d physics & BC data")
    ap.add_argument("files", nargs="+", type=Path)
    a = ap.parse_args(argv)

    user, key = credentials()
    for p in a.files:
        if not p.is_file():
            sys.exit(f"missing file: {p}")

    tokens = [{"token": upload_blob(p, user, key)} for p in a.files]

    # Check if dataset exists
    v_code, _ = _json_req(f"{API}/datasets/view/{user}/{a.slug}", "GET", auth_header(user, key))
    if v_code == 200:
        print(f"Creating new version on existing dataset {user}/{a.slug}...", flush=True)
        code, resp = _json_req(
            f"{API}/datasets/create/version/{user}/{a.slug}",
            "POST",
            auth_header(user, key),
            {"versionNotes": a.notes, "files": tokens, "deleteOldVersions": False},
        )
    else:
        print(f"Creating new private dataset {user}/{a.slug}...", flush=True)
        code, resp = _json_req(
            f"{API}/datasets/create/new",
            "POST",
            auth_header(user, key),
            {
                "ownerSlug": user,
                "slug": a.slug,
                "title": a.title,
                "isPrivate": True,
                "licenseName": "CC0-1.0",
                "files": tokens,
            },
        )

    if code not in (200, 201) or resp.get("error"):
        sys.exit(f"dataset create/version failed ({code}): {resp}")
    print(json.dumps(resp, indent=2))
    print(f"Dataset URL: https://www.kaggle.com/datasets/{user}/{a.slug}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
