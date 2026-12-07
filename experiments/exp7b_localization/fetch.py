"""Restore the exact 88 original mesh files from the Experiment 8 hash manifest."""

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SOURCES = (
    ("trimesh", "mikedh/trimesh", "models"),
    ("prusa_test", "prusa3d/PrusaSlicer", "tests/data"),
    ("cura", "Ultimaker/Cura", "resources/meshes"),
    ("common3d", "alecjacobson/common-3d-test-models", "data"),
)


def get(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "forma-exp7b-loc"}
            )
            with urllib.request.urlopen(request, timeout=45) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def restore(dest):
    expected = json.loads((EXP / "results/exp8_rung3/mesh_sources.json").read_text())[
        "sha256"
    ]
    dest.mkdir(parents=True, exist_ok=True)
    jobs = []
    for prefix, repo, folder in SOURCES:
        required = [
            s
            for s in expected
            if s.startswith(prefix + "_") and not (dest / s).exists()
        ]
        if not required:
            continue
        files = json.loads(
            get(f"https://api.github.com/repos/{repo}/contents/{folder}")
        )
        for item in files:
            name = prefix + "_" + item["name"].lower().replace(" ", "_")
            if name in required:
                jobs.append((name, item["download_url"]))

    def download(job):
        name, url = job
        data = get(url)
        assert hashlib.sha256(data).hexdigest() == expected[name], name
        (dest / name).write_bytes(data)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(download, jobs))
    for name, digest in expected.items():
        path = dest / name
        if not path.exists():
            shutil.copyfile(EXP / "data/real_meshes_pool" / name, path)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    print(f"Verified {len(expected)} original mesh files.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    restore(ap.parse_args().dest)
