"""E-V38 data (2026-12-13): a larger COCO training sample for HPM-Pose, as a crop cache.

    python ev38_data.py --images 20000            1) downloads what is missing (in parallel)  2) builds the crop cache

Why: the model was trained on 5,000 COCO images (about 12,500 people).  Earlier runs (E-V13) showed that more data and
more steps both still help, and E-V37 showed that raised arms are rare in the data (about 11 % of the people).

Selection: the first N train2017 images in the SAME order pose_data.py uses (sha256 of "ACCESS-DANCE/coco-v1/<id>"),
so the 5,000 images of work/pose_coco5000 are exactly the first 5,000 of this list (checked against its joints.csv when
that file is there).  Same people filter and the same crop rule as pose_data.emit + train_square.public_set:
person box x 1.25, 128 x 128, bilinear; joints outside the crop are 'not labelled'.  val2017 is never touched here.

Download: only public COCO images from the official bucket (the same HTTPS source pose_data.py uses, TLS verified),
several connections at once because one image at a time took about 2 s each.  Images go into the cache pose_data.py
already uses (work/cache/coco2017/train2017); existing files are never downloaded again or changed.
COCO annotations: CC BY 4.0.  Images: Flickr licences per image (id in the annotation file).  Local use only:
work/ is git-ignored, nothing is uploaded.

New files only:   work/ev38_data/train<N>_crops.npy   (people, 128, 128, 3) uint8, read as a memory map when training
                  work/ev38_data/train<N>_meta.npz    points (people, 8, 2) crop px, image_id, ann_id, bbox, visibility
                  work/ev38_data/train<N>_manifest.json
"""
import argparse
import hashlib
import http.client
import json
import os
import shutil
import ssl
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pose_data as PD      # noqa: E402  (parse_annotations, UPPER, COCO_DEFAULT: the same rules as the 5,000-image sample)

WORK = HERE / "work"
CACHE = WORK / "cache" / "coco2017"
AGENT = "ACCESS-DANCE research dataset importer/1.0"
LIMIT = 12_000_000


def selection(doc, n):
    """Same people and the same image order as pose_data.emit."""
    names, images, people = PD.parse_annotations(doc)
    order = sorted(people, key=lambda i: hashlib.sha256(f"ACCESS-DANCE/coco-v1/{i}".encode()).digest())
    return names, images, people, (order[:n] if n else order)


def load_doc(archive):
    with zipfile.ZipFile(archive) as z, z.open("annotations/person_keypoints_train2017.json") as stream:
        return json.load(stream)


# ------------------------------------------------------------------ download
class Fetcher:
    def __init__(self, base, folder, workers):
        u = urlparse(base)
        if u.scheme != "https" and not (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost")):
            raise SystemExit("the image source must be HTTPS")
        self.u, self.folder, self.workers = u, Path(folder), workers
        self.local = threading.local()
        self.lock = threading.Lock()
        self.done = self.bytes = self.failed = 0
        self.errors = []

    def conn(self, fresh=False):
        c = getattr(self.local, "c", None)
        if c is not None and fresh:
            try:
                c.close()
            except Exception:
                pass
            c = None
        if c is None:
            if self.u.scheme == "https":
                c = http.client.HTTPSConnection(self.u.hostname, self.u.port or 443, timeout=40, context=ssl.create_default_context())
            else:
                c = http.client.HTTPConnection(self.u.hostname, self.u.port or 80, timeout=40)
            self.local.c = c
        return c

    def one(self, name):
        path = self.folder / name
        if path.is_file() and 0 < path.stat().st_size <= LIMIT:
            return
        url = f"{self.u.path.rstrip('/')}/train2017/{name}"
        err = None
        for attempt in range(6):
            try:
                c = self.conn(fresh=attempt > 0)
                c.request("GET", url, headers={"User-Agent": AGENT, "Connection": "keep-alive"})
                r = c.getresponse()
                data = r.read()
                if r.status != 200:
                    raise ValueError(f"HTTP {r.status}")
                size = r.getheader("Content-Length")
                if not data or len(data) > LIMIT or (size and int(size) != len(data)) or data[:2] != b"\xff\xd8":
                    raise ValueError("empty, incomplete, too large or not a JPEG")
                temp = path.with_name(f"{name}.partial.{threading.get_ident()}")
                temp.write_bytes(data)
                if path.exists():                       # another run finished it in the meantime: keep that file
                    temp.unlink()
                else:
                    os.replace(temp, path)
                with self.lock:
                    self.done += 1
                    self.bytes += len(data)
                return
            except Exception as e:                      # network hiccup: new connection, wait a little, try again
                err = e
                time.sleep(min(20, 1.5 * (attempt + 1)))
        with self.lock:
            self.failed += 1
            if len(self.errors) < 5:
                self.errors.append(f"{name}: {err}")

    def run(self, names):
        todo = [n for n in names if not ((self.folder / n).is_file() and (self.folder / n).stat().st_size > 0)]
        print(f"images wanted {len(names)}, already here {len(names) - len(todo)}, to download {len(todo)}  ({self.workers} connections)", flush=True)
        if not todo:
            return 0
        self.folder.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        stop = threading.Event()

        def progress():
            while not stop.wait(10):
                with self.lock:
                    d, b, f = self.done, self.bytes, self.failed
                rate = d / max(time.time() - t0, 1e-6)
                left = (len(todo) - d - f) / max(rate, 1e-6)
                print(f"  {d + f}/{len(todo)}  {b / 1e6:.0f} MB  {rate:.1f} images/s  about {left / 60:.1f} min left" + (f"  failed {f}" if f else ""), flush=True)

        th = threading.Thread(target=progress, daemon=True)
        th.start()
        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(self.one, todo))
        stop.set()
        print(f"downloaded {self.done} images, {self.bytes / 1e6:.0f} MB in {time.time() - t0:.0f} s; failed {self.failed}", flush=True)
        for e in self.errors:
            print("   ", e)
        return self.failed


# ------------------------------------------------------------------ crops
def person_rows(names, images, people, order):
    """Annotation-only pass: every eligible person with crop transform and joints in crop pixels (same maths as public_set)."""
    upper = [names.index(n) for n in PD.UPPER]
    out, listed = [], []
    for item_id in order:
        for ann_id, bbox, points in people[item_id]:
            if not any(points[j][2] > 0 for j in upper):            # pose_data.emit: nobody without a labelled upper-body joint
                continue
            listed.append(f"coco2017/{item_id}/{ann_id}")           # exactly the people pose_data.emit writes into joints.csv
            x, y, w, h = bbox
            side = max(w, h) * 1.25
            scale = 128 / side
            offset = np.array([x + (w - side) / 2, y + (h - side) / 2], dtype=np.float32)
            raw = np.array([[float(points[j][0]), float(points[j][1])] if points[j][2] else [np.nan, np.nan] for j in upper], dtype=np.float32)
            point = (raw - offset) * scale
            point[((point < 0) | (point >= 128)).any(-1)] = np.nan
            if not np.isfinite(point).all(-1).any():                # public_set(train): nobody without a joint inside the crop
                continue
            out.append(dict(image_id=int(item_id), ann_id=int(ann_id), bbox=(x, y, w, h), offset=offset, scale=scale, point=point,
                            vis=[int(points[j][2]) for j in upper], file=images[item_id]["file_name"]))
    return out, listed


def build(rows, folder, out_crops, threads):
    import cv2
    from PIL import Image
    crops = np.lib.format.open_memmap(out_crops, mode="w+", dtype=np.uint8, shape=(len(rows), 128, 128, 3))
    by_image = {}
    for i, r in enumerate(rows):
        by_image.setdefault(r["file"], []).append(i)
    files = list(by_image)
    done = [0]
    t0 = time.time()

    def work(name):
        with Image.open(folder / name) as image:                    # the decoder public_set uses, so crops are identical
            rgb = np.asarray(image.convert("RGB"))
        for i in by_image[name]:
            r = rows[i]
            tf = np.column_stack((np.eye(2, dtype=np.float32) * r["scale"], -r["offset"] * r["scale"]))
            crops[i] = cv2.warpAffine(rgb, tf, (128, 128), flags=cv2.INTER_LINEAR)
        done[0] += 1
        if done[0] % 2000 == 0:
            print(f"  crops: {done[0]}/{len(files)} images  {time.time() - t0:.0f} s", flush=True)

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(work, files))
    crops.flush()
    print(f"crops written: {len(rows)} people from {len(files)} images in {time.time() - t0:.0f} s", flush=True)


def check_first(listed, order, path, n=5000):
    """The first n images of this list must be the existing pose_coco5000 sample: the same people in the same order."""
    import csv
    path = Path(path)
    if not path.is_file() or len(order) < n:
        return f"not checked ({path} not found, or fewer than {n} images selected)"
    seen, theirs = set(), []
    with path.open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["person"] not in seen:
                seen.add(row["person"])
                theirs.append(row["person"])
    first = set(order[:n])
    mine = [p for p in listed if int(p.split("/")[1]) in first]
    if mine != theirs:
        k = next((i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y), min(len(mine), len(theirs)))
        raise SystemExit(f"STOP: the first {n} images of this selection are not the existing sample "
                         f"({len(mine)} people here, {len(theirs)} in {path.name}, first difference at person {k}); nothing was written")
    return f"ok: the first {n} images are the existing sample ({len(theirs)} people, same order)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=int, default=20000, help="first N train2017 images of the fixed order (0 = all with people)")
    ap.add_argument("--workers", type=int, default=16, help="download connections at once")
    ap.add_argument("--threads", type=int, default=8, help="threads for decoding")
    ap.add_argument("--out", default=str(WORK / "ev38_data"))
    ap.add_argument("--archive", default=str(CACHE / "annotations_trainval2017.zip"))
    ap.add_argument("--cache", default=str(CACHE / "train2017"))
    ap.add_argument("--base", default=PD.COCO_DEFAULT, help="official COCO bucket (HTTPS)")
    ap.add_argument("--no-download", action="store_true", help="only build from images that are already here")
    ap.add_argument("--check-csv", default=str(WORK / "pose_coco5000" / "train2017" / "joints.csv"), help="existing sample to compare with")
    ap.add_argument("--check-n", type=int, default=5000)
    ap.add_argument("--allow-missing", type=int, default=0, help="go on when at most this many images (none of the first --protect-first) cannot be downloaded; they are left out and listed")
    ap.add_argument("--protect-first", type=int, default=20000, help="these first images may never be left out (stage 1 and its held-out people)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"train{a.images}" if a.images else "trainall"
    f_crops, f_meta, f_man = out / f"{tag}_crops.npy", out / f"{tag}_meta.npz", out / f"{tag}_manifest.json"
    if f_man.exists():
        print(f"exists, nothing to do: {f_man}")
        return 0
    if not Path(a.archive).is_file():
        raise SystemExit(f"annotation archive not found: {a.archive}\n(it is downloaded by pose_data.py --coco; the 5,000-image run left it in work/cache/coco2017)")
    t0 = time.time()
    print("reading the annotation file (about half a minute) ...", flush=True)
    doc = load_doc(a.archive)
    names, images, people, order = selection(doc, a.images)
    del doc
    print(f"train2017 images with annotated people: {len(people)}; selected {len(order)}  [{time.time() - t0:.0f} s]", flush=True)
    rows, listed = person_rows(names, images, people, order)
    note = check_first(listed, order, a.check_csv, a.check_n)
    print("check:", note, flush=True)
    files = [images[i]["file_name"] for i in order]
    folder = Path(a.cache)
    if not a.no_download:
        missing = sum(1 for n in files if not (folder / n).is_file())
        free = shutil.disk_usage(out).free
        need = missing * 170_000 + len(rows) * 49_152 + 2_000_000_000
        print(f"disk: free {free / 1e9:.1f} GB, needed about {need / 1e9:.1f} GB ({missing} images to download, {len(rows)} crops)", flush=True)
        if free < need:
            raise SystemExit("STOP: not enough free disk space; use a smaller --images")
        failed = Fetcher(a.base, folder, a.workers).run(files)
        if failed > a.allow_missing:
            raise SystemExit(f"STOP: {failed} images could not be downloaded. Run the same command again: only the missing ones are fetched.")
    gone = [n for n in files if not (folder / n).is_file()]
    first_check = set(files[:max(a.check_n, a.protect_first)])        # the stage-1 images (and the held-out 'select' people) must all be there
    if gone and (len(gone) > a.allow_missing or first_check & set(gone)):
        raise SystemExit(f"STOP: {len(gone)} images are not in {folder} (first: {gone[0]})")
    skipped = []
    if gone:                                                          # left out, listed in the manifest; the order of the others is unchanged
        gone_ids = {i for i in order if images[i]["file_name"] in set(gone)}
        before = len(rows)
        rows = [r for r in rows if r["image_id"] not in gone_ids]
        skipped = [dict(file=n, people=before - len(rows)) for n in gone]
        print(f"note: {len(gone)} image(s) could not be downloaded after repeated tries and are left out ({before - len(rows)} people): {gone}", flush=True)
    if f_crops.exists():                                            # an interrupted build: keep it aside, never overwrite
        f_crops.rename(f_crops.with_name(f_crops.name + f".interrupted_{int(time.time())}"))
    build(rows, folder, f_crops, a.threads)
    point = np.stack([r["point"] for r in rows])
    raised = np.array([[bool(np.isfinite(p[[4 + q, q]]).all() and p[4 + q, 1] < p[q, 1]) for q in (0, 1)] for p in point])
    np.savez_compressed(f_meta, point=point, image_id=np.array([r["image_id"] for r in rows], np.int64),
                        ann_id=np.array([r["ann_id"] for r in rows], np.int64), bbox=np.array([r["bbox"] for r in rows], np.float32),
                        offset=np.stack([r["offset"] for r in rows]), scale=np.array([r["scale"] for r in rows], np.float64),
                        vis=np.array([r["vis"] for r in rows], np.uint8), order=np.array(order, np.int64),
                        joints=np.array(list(PD.UPPER)))
    man = dict(experiment="E-V38 data", images=len(order), people=len(rows), people_with_raised_wrist=int(raised.any(1).sum()),
               raised_wrists=int(raised.sum()), labelled_joints=int(np.isfinite(point).all(-1).sum()),
               selection="first N train2017 images by sha256('ACCESS-DANCE/coco-v1/<image id>'), as pose_data.py",
               people_rule="non-crowd person with keypoints, at least one labelled upper-body joint, at least one inside the crop",
               crop="person box x 1.25, 128 x 128, bilinear (PIL decode + cv2.warpAffine), as train_square.public_set",
               check_first_5000=note, images_left_out=skipped, source=a.base, annotation_license="COCO annotations CC BY 4.0",
               image_license="per image (Flickr), see the annotation file; local use only, not redistributed",
               files=dict(crops=f_crops.name, meta=f_meta.name), seconds=round(time.time() - t0, 1),
               created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    f_man.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("images", "people", "people_with_raised_wrist", "raised_wrists", "seconds")}))
    print("written:", f_man)
    return 0


if __name__ == "__main__":
    sys.exit(main())
