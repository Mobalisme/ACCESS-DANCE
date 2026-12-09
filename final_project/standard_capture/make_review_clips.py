"""Turn candidate rows (action_candidates.py) into short review clips + a review sheet.  E-C1 helper.

Overlapping candidates are merged into one clip, so a reviewer watches each moment once and ticks the
labels that really happen.  Each clip has 0.5 s of context on both sides and the proposed labels
burned into the top of the frame.  Videos stay on the PC (never committed).
  python standard_capture/make_review_clips.py --video data/capture_videos/<file>.mp4 \
         --candidates <candidates.csv> --out data/review_clips/<video stem>
Writes <out>/clip_XXXX.mp4 and <out>/review_sheet.csv with columns
  clip, start_s, end_s, proposed_labels, accepted_labels (fill in), reviewer, notes
Accepted rows can be copied into standard_capture/annotations.csv with status=reviewed.
"""
import argparse, csv
from pathlib import Path
import cv2


def groups(rows, gap):
    rows = sorted(rows, key=lambda r: float(r["start_s"]))
    out = []
    for r in rows:
        s, e = float(r["start_s"]), float(r["end_s"])
        if out and s <= out[-1]["end"] + gap:
            out[-1]["end"] = max(out[-1]["end"], e)
            out[-1]["labels"].add(r["action_name"])
        else:
            out.append(dict(start=s, end=e, labels={r["action_name"]}))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True); ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--context", type=float, default=0.5)
    ap.add_argument("--min-confidence", type=float, default=0.0)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.candidates, encoding="utf-8-sig")) if float(r["confidence"]) >= a.min_confidence]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    sheet = []
    for k, g in enumerate(groups(rows, a.context)):
        s, e = max(0, g["start"] - a.context), g["end"] + a.context
        cap.set(cv2.CAP_PROP_POS_MSEC, s * 1000)
        name = f"clip_{k:04d}.mp4"
        wr = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        text = " / ".join(sorted(g["labels"]))
        while True:
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            ok, frame = cap.read()
            if not ok or t > e:
                break
            inside = g["start"] <= t <= g["end"]
            cv2.rectangle(frame, (0, 0), (size[0], 34), (0, 0, 0) if not inside else (0, 90, 0), -1)
            cv2.putText(frame, f"{t:6.2f}s  {text}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            wr.write(frame)
        wr.release()
        sheet.append(dict(clip=name, start_s=round(g["start"], 3), end_s=round(g["end"], 3),
                          proposed_labels=";".join(sorted(g["labels"])), accepted_labels="", reviewer="", notes=""))
    with open(out / "review_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]) if sheet else ["clip"]); w.writeheader(); w.writerows(sheet)
    print(f"{len(sheet)} review clips from {len(rows)} candidates -> {out}")
