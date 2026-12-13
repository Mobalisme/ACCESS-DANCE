"""Existing-AI baseline on the SAME independent test people: MediaPipe Pose Landmarker (Tasks) vs HPM.

Same people as eval_independent.py (COCO val1000 minus the 62 dev images), same ground-truth person box, same
square crop rule (1.25 x max side), same 8 joints, same visibility rules, same normalisation
(error / max box side).  Common joints (MediaPipe 33 -> COCO):  11 L shoulder, 12 R shoulder, 13 L elbow,
14 R elbow, 15 L wrist, 16 R wrist, 23 L hip, 24 R hip (person's own left / right in both).

Two input settings, both reported:
  crop128   exactly the 128x128 pixels HPM sees, upscaled x2 (bilinear) to 256 for MediaPipe
  crop256   the same box cut directly from the original image at 256x256 (more pixels: MediaPipe's
            favourable setting; HPM was trained at 128)
MediaPipe runs its own person detector inside the crop.  If it finds nobody, every joint of that person is a
MISS: counted as wrong in PCK and reported as a miss rate.  PCK over detected people only is reported too.
MediaPipe is not tuned or re-trained; num_poses = 1; IMAGE mode; default confidences.
Speed: wall time per crop on THIS machine's MediaPipe Python runtime (CPU on Windows) - not comparable with
the HPM GPU batch timings; both hardware settings are recorded.  MediaPipe parameters are not published:
the .task file size and sha256 are recorded instead.
This does not touch HPM or its lock file (VAL1000_USED.json); it writes VAL1000_MEDIAPIPE_USED.json.

  python -B eval_mediapipe_val1000.py work/final_eval_mediapipe_20261212 --model pose_landmarker_full.task --confirm val1000-mediapipe
"""
import argparse, json, platform, sys, time
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("ev", HERE / "eval_independent.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

MP_IDX = [11, 12, 13, 14, 15, 16, 23, 24]
LOCK = ev.WORK / "VAL1000_MEDIAPIPE_USED.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--confirm", default="")
    ap.add_argument("--limit", type=int, default=0, help="first N people only (smoke test; result marked)")
    a = ap.parse_args()
    if a.confirm != "val1000-mediapipe":
        sys.exit("refusing: --confirm val1000-mediapipe is required")
    if LOCK.exists() and not a.limit:
        sys.exit(f"refusing: {LOCK} exists (MediaPipe was already evaluated on val1000)")
    if not Path(a.model).is_file():
        sys.exit(f"model file not found: {Path(a.model).resolve()}")
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(a.model)), running_mode=vision.RunningMode.IMAGE, num_poses=1))
    out = Path(a.out)                                    # created only after the model loaded; an EMPTY dir left by
    if out.exists() and any(out.iterdir()):              # a failed start is reused, a dir with results never
        sys.exit(f"refusing: {out} already has results")
    out.mkdir(parents=True, exist_ok=True)
    rep, dev = ev.check(ev.MODELS, ["F", "FD", "DHD"], [416, 417, 418])
    _, rows = ev.load_rows(dev)
    if a.limit:
        rows = rows[:a.limit]
    else:
        LOCK.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), out=str(out), model=str(a.model),
                                        model_sha256=ev.sha256(a.model)), indent=1))
    from PIL import Image
    res = {}
    for setting in ("crop128", "crop256"):
        per_joint = {j: [] for j in ev.JOINTS}; by_vis = {}; miss_people = 0; miss_joints = 0; ms = []
        cur_img, cur_rgb = None, None
        for r in rows:
            if setting == "crop128":
                img = cv2.resize(r[0], (256, 256), interpolation=cv2.INTER_LINEAR); f = 2.0
            else:
                path = r[6][0]["image"]
                if path != cur_img:
                    with Image.open(path) as im:
                        cur_rgb = np.asarray(im.convert("RGB")); cur_img = path
                s2 = r[5] * 2                                           # 256 / side
                T = np.array([[s2, 0, -r[4][0] * s2], [0, s2, -r[4][1] * s2]], np.float32)
                img = cv2.warpAffine(cur_rgb, T, (256, 256), flags=cv2.INTER_LINEAR); f = 2.0
            t0 = time.perf_counter()
            det = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
            ms.append((time.perf_counter() - t0) * 1000)
            found = bool(det.pose_landmarks)
            if found:
                L = det.pose_landmarks[0]
                pred = np.array([[L[i].x * 256 / f, L[i].y * 256 / f] for i in MP_IDX])   # -> 128 crop coords
            else:
                miss_people += 1
            for j, name in enumerate(ev.JOINTS):
                ref = r[6][j]
                if not ref["x_px"] or not np.isfinite(r[1][j]).all():
                    continue
                e = float(np.linalg.norm(pred[j] - r[1][j]) / (128 / 1.25)) if found else np.inf
                miss_joints += int(not found)
                per_joint[name].append(e); by_vis.setdefault(ref["visibility"], []).append(e)
        allv = np.concatenate([np.array(v) for v in per_joint.values()])
        pck = lambda v, t: round(float((np.asarray(v) <= t).mean()), 4) if len(v) else None
        det_only = allv[np.isfinite(allv)]
        res[setting] = dict(pck005=pck(allv, .05), pck01=pck(allv, .1), n_joints=int(allv.size),
                            missed_people=miss_people, people=len(rows), miss_rate_people=round(miss_people / max(len(rows), 1), 4),
                            missed_joints=miss_joints, pck01_detected_only=pck(det_only, .1), pck005_detected_only=pck(det_only, .05),
                            per_joint={k: dict(pck005=pck(v, .05), pck01=pck(v, .1), n=len(v)) for k, v in per_joint.items()},
                            by_visibility={k: dict(pck005=pck(v, .05), pck01=pck(v, .1), n=len(v)) for k, v in by_vis.items()},
                            ms_per_crop=ev.tstats(ms))
        print(setting, {k: res[setting][k] for k in ("pck005", "pck01", "miss_rate_people", "pck01_detected_only")},
              "ms/crop median", res[setting]["ms_per_crop"]["median"], flush=True)
    meta = dict(model=str(a.model), model_bytes=Path(a.model).stat().st_size, model_sha256=ev.sha256(a.model),
                mediapipe=getattr(mp, "__version__", "?"), python=platform.python_version(), machine=platform.platform(),
                processor=platform.processor(), limit=a.limit or None, at=time.strftime("%Y-%m-%d %H:%M:%S"),
                excluded_dev_images=rep["data"]["excluded_images"])
    (out / "results_mediapipe.json").write_text(json.dumps(dict(meta=meta, results=res), indent=1, ensure_ascii=False))
    lm.close()


if __name__ == "__main__":
    main()
