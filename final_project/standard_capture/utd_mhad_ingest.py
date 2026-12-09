"""Register UTD-MHAD RGB clips into standard_capture/sessions.csv + annotations.csv (source=public, posture=standing).

Only actions whose meaning matches an ACCESS DANCE label are marked status=reviewed. Unclear matches are written
with status=review (excluded from training) until someone watches the clips and confirms.
Public subjects go to train/val only (never test). Subject s8 -> val, others -> train (whole subject, never mixed).

Usage (from final_project/): python standard_capture/utd_mhad_ingest.py data/capture_videos/public/utd_mhad
(the folder must contain a<i>_s<j>_t<k>_color.avi files from RGB_Data.zip)
"""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# action id -> (ACCESS label, status, note)
MAP = {
    1: ("Arm Sweep", "reviewed", "right arm swipe to the left"),
    2: ("Arm Sweep", "reviewed", "right arm swipe to the right"),
    4: ("Clap", "reviewed", "two hand front clap"),
    6: ("Arm Cross", "reviewed", "cross arms in the chest"),
    18: ("Forward Reach", "review", "two hand push: both arms, confirm it matches Forward Reach"),
    3: ("Arm Wave", "review", "right hand wave (greeting): may be Wrist Wave rather than Arm Wave"),
    9: ("Arm Circle", "review", "hand draws a circle: may be smaller than a whole-arm circle"),
    10: ("Arm Circle", "review", "hand draws a circle counter-clockwise"),
    16: ("Elbow Flex", "review", "arm curl = flex+extend cycle; needs splitting by elbow angle"),
}
NAME = re.compile(r"a(\d+)_s(\d+)_t(\d+)_color\.avi$", re.I)


def append(path, rows, fields, key):
    """Merge rows into a CSV, keeping existing rows/columns and skipping duplicates by key."""
    old, header = [], []
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as f:
            r = csv.DictReader(f)
            header, old = list(r.fieldnames or []), list(r)
    header += [c for c in fields if c not in header]
    seen = {tuple(r.get(k, "") for k in key) for r in old}
    new = [r for r in rows if tuple(r[k] for k in key) not in seen]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header, restval="")
        w.writeheader()
        w.writerows(old + new)
    return len(new)


if __name__ == "__main__":
    import cv2
    folder = Path(sys.argv[1]).resolve()
    videos_root = (HERE.parent / "data" / "capture_videos").resolve()
    rel_base = folder.relative_to(videos_root)
    S, A = [], []
    for f in sorted(folder.glob("*_color.avi")):
        m = NAME.search(f.name)
        if not m:
            continue
        act, subj, trial = map(int, m.groups())
        if act not in MAP:
            continue
        cap = cv2.VideoCapture(str(f))
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
        cap.release()
        label, status, note = MAP[act]
        vf = str(rel_base / f.name).replace("\\", "/")
        S.append(dict(video_file=vf, person_id=f"UTD_s{subj}", session_id=f"t{trial}", view="front",
                      location="UTD lab", recorded_date="", source="public:UTD-MHAD",
                      source_url="https://personal.utdallas.edu/~kehtar/UTD-MHAD.html", consent="public dataset",
                      split="val" if subj == 8 else "train", posture="standing",
                      notes=f"a{act}: {note}"))
        A.append(dict(video_file=vf, action_name=label, start_s="0", end_s=f"{n / fps:.3f}",
                      reviewer="dataset_label", status=status, notes=f"UTD-MHAD a{act} whole clip"))
    sf = ["video_file", "person_id", "session_id", "view", "location", "recorded_date", "source", "source_url",
          "consent", "split", "posture", "notes"]
    af = ["video_file", "action_name", "start_s", "end_s", "reviewer", "status", "notes"]
    print("sessions added", append(HERE / "sessions.csv", S, sf, ("video_file",)))
    print("annotations added", append(HERE / "annotations.csv", A, af, ("video_file", "action_name")))
