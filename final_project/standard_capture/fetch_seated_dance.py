"""Fetch public seated-dance videos listed in standard_capture/seated_dance_sources.csv and register them.

- Downloads YouTube entries with status=fetch via pytubefix (the same library scripts/p1 uses),
  to data/capture_videos/public/seated_dance/<source_id>.mp4
- Adds one sessions.csv row per video: source=public:seated-dance, posture=seated, person_id=person_group,
  split=train. Videos by the same performer share a person_id, so they never cross splits.
- No action labels are created here: seated-dance videos have no ground truth until intervals are reviewed.
- Videos stay local (gitignored). Only keypoints and labels go to the repository.

Usage (from final_project/): python standard_capture/fetch_seated_dance.py
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "capture_videos" / "public" / "seated_dance"


def merge(path, rows, key):
    old, header = [], []
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as f:
            r = csv.DictReader(f)
            header, old = list(r.fieldnames or []), list(r)
    for row in rows:
        header += [c for c in row if c not in header]
    seen = {tuple(r.get(k, "") for k in key) for r in old}
    new = [r for r in rows if tuple(r[k] for k in key) not in seen]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header, restval="")
        w.writeheader()
        w.writerows(old + new)
    return len(new)


def fetch(url, target):
    from pytubefix import YouTube
    yt = YouTube(url)
    stream = (yt.streams.filter(progressive=True, file_extension="mp4").order_by("resolution").desc().first()
              or yt.streams.filter(file_extension="mp4").first())
    stream.download(output_path=str(target.parent), filename=target.name)
    return yt.title, yt.author, stream.resolution, stream.fps


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sources = list(csv.DictReader((HERE / "seated_dance_sources.csv").open(encoding="utf-8-sig")))
    sessions, log = [], []
    for s in sources:
        if s["status"] != "fetch":
            continue
        target = OUT / f"{s['source_id']}.mp4"
        try:
            if target.exists():
                info = ("", "", "", "")
                print("exists", target.name)
            else:
                info = fetch(s["url"], target)
                print("downloaded", target.name, info)
        except Exception as e:  # keep going; report at the end
            log.append((s["source_id"], repr(e)))
            continue
        sessions.append(dict(video_file=f"public/seated_dance/{target.name}", recording_id="",
                             person_id=s["person_group"], session_id=s["source_id"], view="unknown",
                             location="", recorded_date="", source="public:seated-dance", source_url=s["url"],
                             consent="public video; cite source, no redistribution", split="train",
                             posture="seated", notes=f"{s['title']} | channel: {info[1]} | {info[2]} {info[3]}fps"))
    print("sessions added", merge(HERE / "sessions.csv", sessions, ("video_file",)))
    for sid, err in log:
        print("FAILED", sid, err)
