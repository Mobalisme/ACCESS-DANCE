"""ACCESS DANCE standard-capture pipeline.

videos + sessions.csv + annotations.csv
  -> MediaPipe Pose world landmarks per video (same format as scripts/p1_create_raw_keypoints.py)
  -> one keypoint file per annotated action interval
  -> per-class audit of distinct videos / people / splits (course rule: >=5 distinct videos per class)
  -> X_train/y_train/X_val/y_val in the format scripts/p3_train_mlp.py reads, split by the
     split column of sessions.csv (whole people/sessions, never individual windows)

Usage (from final_project/):
  python standard_capture/capture_pipeline.py extract  --videos data/capture_videos
  python standard_capture/capture_pipeline.py audit
  python standard_capture/capture_pipeline.py build    --classes "Arm Raise" "Clap" "Side Lean"
"""
import argparse
import csv
import datetime as dt
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
KEYPOINTS = DATA / "capture_keypoints"
SEGMENTS = DATA / "capture_segments"
SEQ_LENGTH = 30   # must match scripts/p2_create_dataset.py
STRIDE = 15
# 2026-12-09 (F-2): real seated actions last ~0.4 s (12 frames), so a 30-frame minimum dropped 48 of 49.
# Segments are now kept from MIN_SEG_FRAMES; build() (course baseline) still makes 30-frame windows only,
# so short segments simply yield no baseline windows and are counted in split_report.json.
MIN_SEG_FRAMES = 3
MIN_VIDEOS = 5
SPLITS = ("train", "val", "test")
# 2026-12-09 data policy (see DATA_POLICY.md): ACCESS DANCE analyses dance and general movement, not
# rehabilitation or clinical function. These sources are kept on disk but never enter audit/training.
EXCLUDED_SOURCES = ("public:UL-Stroke", "public:UCO", "public:EHWGesture", "public:UL-RED")
CATALOG = json.loads((HERE / "catalog_30.json").read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if not r.get("notes", "").startswith("예시 행")]


SESSIONS_PATH = [None]


def sessions(path):
    SESSIONS_PATH[0] = path
    rows = read_csv(path)
    by_video, person_split = {}, {}
    for r in rows:
        v = r["video_file"].strip()
        if not v or v in by_video:
            raise ValueError(f"Empty or duplicated video_file in sessions: {v!r}")
        if r["split"] not in SPLITS:
            raise ValueError(f"{v}: split must be one of {SPLITS}")
        if not r["person_id"].strip():
            raise ValueError(f"{v}: person_id is required (use UNKNOWN_<source> for public videos)")
        p = r["person_id"].strip()
        if person_split.setdefault(p, r["split"]) != r["split"]:
            raise ValueError(f"Person {p} appears in both {person_split[p]} and {r['split']}")
        if r.get("source", "").strip() in EXCLUDED_SOURCES:
            print(f"excluded by data policy: {v} ({r['source']})")
            continue
        by_video[v] = r
    return by_video


def extract(args):
    import cv2
    import mediapipe as mp
    reg = sessions(args.sessions)
    KEYPOINTS.mkdir(parents=True, exist_ok=True)
    for name in reg:
        src = Path(args.videos) / name
        out = KEYPOINTS / (Path(name).stem + ".npz")
        if out.exists():
            print("cached", out.name)
            continue
        if not src.is_file():
            print("MISSING video", src)
            continue
        # a new tracker per video, so smoothing never carries over from the previous video (2026-12-10)
        pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                      enable_segmentation=False, min_detection_confidence=0.5,
                                      min_tracking_confidence=0.5)
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS)
        rows, times, image_xy, i = [], [], [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for j, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append((i, j, lm.x, -lm.y, lm.z, lm.visibility))  # same sign convention as p1
            # 2D image landmarks (normalised 0..1, y down) for the common motion format (motion_core)
            image_xy.append([(lm.x, lm.y) for lm in res.pose_landmarks.landmark] if res.pose_landmarks
                            else [(np.nan, np.nan)] * 33)
            times.append(t)
            i += 1
        cap.release()
        pose.close()
        np.savez(out, data=np.asarray(rows, dtype=np.float64), frame_time_s=np.asarray(times),
                 fps=fps, frames=i, source=str(src.name),
                 image_xy=np.asarray(image_xy, dtype=np.float32).reshape(i, 33, 2))
        detected = len({r[0] for r in rows})
        print(f"{name}: {i} frames, fps {fps:.2f}, pose detected in {detected} ({detected / max(i, 1):.0%})")


def segment(reg, annotations):
    """Cut reviewed intervals out of the per-video keypoints. Rebuilds SEGMENTS from scratch."""
    if SEGMENTS.exists():
        shutil.rmtree(SEGMENTS)
    kept, skipped = [], []
    count = defaultdict(int)
    for a in annotations:
        v, label = a["video_file"].strip(), a["action_name"].strip()
        if a.get("status", "reviewed") != "reviewed":
            continue
        if label not in CATALOG:
            raise ValueError(f"Unknown action name {label!r}; use catalog_30.json spelling")
        if v not in reg:
            if any(v == r.get("video_file", "").strip() for r in read_csv(SESSIONS_PATH[0])):
                continue  # excluded by data policy
            raise ValueError(f"{v} is annotated but missing from sessions.csv")
        kp = KEYPOINTS / (Path(v).stem + ".npz")
        if not kp.exists():
            skipped.append((v, label, "keypoints not extracted"))
            continue
        z = np.load(kp, allow_pickle=True)
        times, data = z["frame_time_s"], z["data"]
        s, e = float(a["start_s"]), float(a["end_s"])
        if not 0 <= s < e:
            raise ValueError(f"Bad interval {v} {label} {s}-{e}")
        frames = np.flatnonzero((times >= s) & (times < e))   # presentation time, not nominal fps
        part = data[np.isin(data[:, 0], frames)]
        n = len(np.unique(part[:, 0]))
        if n < MIN_SEG_FRAMES:
            skipped.append((v, label, f"only {n} detected frames < {MIN_SEG_FRAMES}"))
            continue
        split = reg[v]["split"]
        count[(v, label)] += 1
        out = SEGMENTS / split / label / f"{Path(v).stem}__{count[(v, label)]:02d}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, data=part, fps=float(z["fps"]), frame_time_s=times[np.unique(part[:, 0]).astype(int)])
        kept.append(dict(video=v, group=reg[v].get("recording_id") or v, person=reg[v]["person_id"], split=split, label=label,
                         frames=n, source=reg[v].get("source", ""), file=str(out.relative_to(ROOT))))
    return kept, skipped


def audit(args):
    reg = sessions(args.sessions)
    kept, skipped = segment(reg, read_csv(args.annotations))
    rows = []
    for label in CATALOG:
        k = [x for x in kept if x["label"] == label]
        vids = {s: {x["group"] for x in k if x["split"] == s} for s in SPLITS}
        people = {x["person"] for x in k}
        trainval = vids["train"] | vids["val"]
        rows.append({
            "action_name": label, "segments": len(k),
            "distinct_videos_total": len(trainval | vids["test"]),
            "distinct_people": len(people),
            "train_videos": len(vids["train"]), "val_videos": len(vids["val"]), "test_videos": len(vids["test"]),
            "seated_videos": len({x["group"] for x in k if reg[x["video"]].get("posture", "seated") != "standing"}),
            "standing_videos": len({x["group"] for x in k if reg[x["video"]].get("posture") == "standing"}),
            "self_recorded_videos": len({x["group"] for x in k if reg[x["video"]].get("source") == "self_recorded"}),
            "public_videos": len({x["group"] for x in k if reg[x["video"]].get("source", "").startswith("public")}),
            "meets_5_videos_trainval": len(trainval) >= MIN_VIDEOS,
            "has_test_video": bool(vids["test"]),
            "videos_still_needed": max(0, MIN_VIDEOS - len(trainval)),
        })
    out = HERE / "capture_audit.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (HERE / "capture_segments.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["video", "group", "person", "split", "label", "frames", "source", "file"])
        w.writeheader()
        w.writerows(kept)
    ready = [r["action_name"] for r in rows if r["meets_5_videos_trainval"] and r["has_test_video"]]
    print(f"segments kept {len(kept)}, skipped {len(skipped)}")
    for s in skipped:
        print("  skipped:", *s)
    print("classes with >=5 train/val videos AND a test video:", ready or "none yet")
    print("written:", out)


def resample(motion, fps, target_fps):
    """Pick frames so consecutive rows are ~1/target_fps s apart (nearest frame; no interpolation)."""
    if not target_fps or not fps or abs(fps - target_fps) < 0.5:
        return motion
    idx = np.round(np.arange(0, len(motion), fps / target_fps)).astype(int)
    return motion[idx[idx < len(motion)]]


def segment_fps(path):
    z = np.load(path, allow_pickle=True)
    return float(z["fps"]) if "fps" in z.files else 0.0


def windows(motion):
    return [motion[i:i + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
            for i in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]


def to_motion(path):
    d = np.load(path, allow_pickle=True)["data"]
    frames = np.unique(d[:, 0])
    out = np.stack([d[d[:, 0] == f][np.argsort(d[d[:, 0] == f][:, 1])][:, 2:5] for f in frames])
    if out.shape[1:] != (33, 3) or not np.isfinite(out).all():
        raise ValueError(f"Bad keypoints {path}")
    return out


def build(args):
    reg = sessions(args.sessions)
    kept, _ = segment(reg, read_csv(args.annotations))
    classes = args.classes
    for c in classes:
        if c not in CATALOG:
            raise ValueError(f"Unknown class {c!r}")
        vids = {x["group"] for x in kept if x["label"] == c and x["split"] in ("train", "val")}
        if len(vids) < MIN_VIDEOS and not args.allow_under_5:
            raise ValueError(f"{c}: {len(vids)} distinct train/val videos < {MIN_VIDEOS}")
    labels = {c: i for i, c in enumerate(classes)}
    target = DATA / "dataset"
    if target.exists():
        backup = DATA / f"dataset_backup_{dt.datetime.now():%Y%m%d_%H%M%S}"
        shutil.move(str(target), str(backup))
        print("existing data/dataset moved to", backup.name)
    target.mkdir(parents=True)
    report = {}
    short = defaultdict(int)
    for split in ("train", "val"):
        X, y = [], []
        for x in kept:
            if x["split"] == split and x["label"] in labels and int(x["frames"]) < SEQ_LENGTH:
                short[f"{split}/{x['label']}"] += 1
            if x["split"] == split and x["label"] in labels:
                f = ROOT / x["file"]
                w = windows(resample(to_motion(f), segment_fps(f), args.target_fps))
                X += w
                y += [labels[x["label"]]] * len(w)
        if not X:
            raise ValueError(f"No {split} windows")
        np.save(target / f"X_{split}.npy", np.asarray(X, np.float32))
        np.save(target / f"y_{split}.npy", np.asarray(y, np.int64))
        report[split] = {c: int(sum(1 for v in y if v == i)) for c, i in labels.items()}
    (target / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    test_dir = DATA / "test_keypoints_capture"
    if test_dir.exists():
        shutil.rmtree(test_dir)
    for x in kept:
        if x["split"] == "test" and x["label"] in labels:
            dst = test_dir / x["label"] / Path(x["file"]).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / x["file"], dst)
    (target / "split_report.json").write_text(json.dumps(dict(
        windows=report, segments_too_short_for_baseline=dict(short), seq_length=SEQ_LENGTH, stride=STRIDE, target_fps=args.target_fps or "source",
        split_rule="sessions.csv split column; a person may appear in only one split",
        train_people=sorted({reg[x['video']]['person_id'] for x in kept if x['split'] == 'train'}),
        val_people=sorted({reg[x['video']]['person_id'] for x in kept if x['split'] == 'val'}),
        test_people=sorted({reg[x['video']]['person_id'] for x in kept if x['split'] == 'test'}),
    ), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"num_classes = {len(labels)}  -> set ActionMLP(num_classes=...) in scripts/p3_train_mlp.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["extract", "audit", "build"])
    p.add_argument("--sessions", default=str(HERE / "sessions.csv"))
    p.add_argument("--annotations", default=str(HERE / "annotations.csv"))
    p.add_argument("--videos", default=str(DATA / "capture_videos"))
    p.add_argument("--classes", nargs="+", default=[])
    p.add_argument("--target-fps", type=float, default=0, help="resample every segment to this rate before windowing")
    p.add_argument("--allow-under-5", action="store_true", help="development only; violates the course rule")
    a = p.parse_args()
    if a.command == "build" and len(a.classes) < 3:
        p.error("build needs at least 3 --classes (course rule)")
    {"extract": extract, "audit": audit, "build": build}[a.command](a)
