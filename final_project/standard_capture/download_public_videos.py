"""Download openly hosted public video datasets for ACCESS DANCE (official URLs only, TLS verified).

Currently automatic:  REHAB24-6 (Zenodo record 13305826, CC BY-NC 4.0, ~5.7 GB total; ~4 GB for the files below)
Browser-only (see README): UTD-MHAD RGB_Data.zip / Skeleton_Data.zip, Mendeley 49h9dcwx5v (Download All)

Usage (from final_project/):
  python standard_capture\\download_public_videos.py rehab24 [--skip-videos]
"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "public_datasets"
REHAB = "https://zenodo.org/records/13305826/files/{}?download=1"
REHAB_FILES = ["Segmentation.csv", "Segmentation.txt", "joints_names.txt", "3d_joints.zip", "2d_joints.zip", "videos.zip"]


def fetch(url, path):
    if path.exists():
        print("exists", path.name, path.stat().st_size)
        return
    tmp = path.with_name(path.name + ".partial")
    req = urllib.request.Request(url, headers={"User-Agent": "ACCESS-DANCE coursework downloader"})
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(4 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r{path.name}: {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)
    print()
    if total and done != total:
        raise IOError(f"Incomplete download {path.name}: {done} of {total} bytes (rerun to retry)")
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["rehab24"])
    p.add_argument("--skip-videos", action="store_true")
    a = p.parse_args()
    out = DEST / "rehab24_6"
    out.mkdir(parents=True, exist_ok=True)
    (out / "SOURCE.txt").write_text("REHAB24-6, https://zenodo.org/records/13305826, CC BY-NC 4.0, "
                                    "academic non-commercial use, cite Cernek et al. SISAP 2024\n", encoding="utf-8")
    for name in REHAB_FILES:
        if a.skip_videos and name == "videos.zip":
            continue
        fetch(REHAB.format(name), out / name)
    print("done:", out)
