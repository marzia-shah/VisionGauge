"""Download the public fastener datasets from Roboflow Universe.

    python tools/fetch_datasets.py --list      show versions, sizes and augmentation
    python tools/fetch_datasets.py             download the versions in DATASETS

Needs ROBOFLOW_API_KEY in the environment. The key is never printed: error
messages from requests can include the full URL, so they are replaced.
"""

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
API = "https://api.roboflow.com"

# name: (workspace, project, version), checked with --list on 2026-12-13.
# factory_seg v2: all 388 images, no augmentation.
# seagrass v6: all 1342 source images; train has 3 augmented copies of each.
# nuts_and_bolts v2: all 100 images, stretched to 640x640.
DATASETS = {
    "factory_seg": ("new-workspace-4yair", "factory_seg", 2),
    "seagrass": ("seagrass-1m5bu", "seagrass-w8t7r", 6),
    "nuts_and_bolts": ("jente-kleinh", "nuts-and-bolts", 2),
}


def key():
    k = os.environ.get("ROBOFLOW_API_KEY")
    if not k:
        sys.exit("ROBOFLOW_API_KEY is not set")
    return k


def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API}/{path}", params={"api_key": key()}, timeout=60, **kw)
    except requests.RequestException as e:
        sys.exit(f"{method} {path}: {type(e).__name__}")
    if r.status_code != 200:
        sys.exit(f"{method} {path}: HTTP {r.status_code}")
    return r.json()


def list_versions():
    for name, (ws, proj, _) in DATASETS.items():
        info = call("GET", f"{ws}/{proj}")
        p = info["project"]
        print(f"\n{name}: {p.get('type')}, {p.get('images')} source images, classes {list(p.get('classes', {}))}")
        for v in info.get("versions", []):
            vid = v["id"].rsplit("/", 1)[-1]
            print(f"  v{vid}: {v.get('images')} images, splits {v.get('splits')}")
            print(f"    preprocessing {json.dumps(v.get('preprocessing'))}")
            print(f"    augmentation {json.dumps(v.get('augmentation'))}")


def export_link(ws, proj, ver, fmt="yolov8"):
    path = f"{ws}/{proj}/{ver}/{fmt}"
    data = call("GET", path)
    if "export" not in data:
        call("POST", path)
        for _ in range(60):
            time.sleep(5)
            data = call("GET", path)
            if "export" in data:
                break
        else:
            sys.exit(f"{path}: export not ready after 5 minutes")
    return data["export"]["link"]


def download(name, ws, proj, ver):
    out = RAW / name
    if out.exists():
        print(f"{name}: already in {out}")
        return
    try:
        r = requests.get(export_link(ws, proj, ver), timeout=600)
    except requests.RequestException as e:
        sys.exit(f"{name}: download failed: {type(e).__name__}")
    if r.status_code != 200:
        sys.exit(f"{name}: download failed: HTTP {r.status_code}")
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(out)
    print(f"{name}: v{ver} -> {out}")


ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true")
args = ap.parse_args()

if args.list:
    list_versions()
else:
    missing = [n for n, (_, _, v) in DATASETS.items() if v is None]
    if missing:
        sys.exit(f"pick a version for {', '.join(missing)} (run --list)")
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (ws, proj, ver) in DATASETS.items():
        download(name, ws, proj, ver)
