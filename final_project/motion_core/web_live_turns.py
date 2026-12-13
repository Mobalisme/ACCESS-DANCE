"""Turn / facing report for a Studio live record (RT-V14c).

python motion_core/web_live_turns.py data/live_sessions/web_live/<record folder or json>

Needs records saved after 2026-12-12 (fields img, c, yaw_cam per reference frame).  No ground truth is used:
  * yaw_cam   body direction from the pose model's own 3D output (0 = facing camera, +-180 = back to camera)
  * order     which side the left shoulder is on in the picture.  Facing the camera, the dancer's left shoulder is on
              the picture's right; with the back to the camera it is on the left.
  * disagree  frames where the 3D direction and the 2D shoulder order contradict each other (|yaw| < 60 but order says
              back, or |yaw| > 120 but order says front).  A disagreement means the model is inconsistent with itself in that
              frame - it is a flag for review, NOT a measured left/right error rate.
Writes turns_report.json next to the record and prints a summary.
"""
import json, sys, math
from pathlib import Path

J = ['nose', 'leye', 'reye', 'lear', 'rear', 'lsh', 'rsh', 'lel', 'rel', 'lwr', 'rwr', 'lhip', 'rhip', 'lkn', 'rkn', 'lan', 'ran']


def main(arg):
    p = Path(arg)
    f = p if p.suffix == ".json" else next(p.glob("live_follow_*.json"))
    d = json.load(open(f, encoding="utf-8"))
    R = [r for r in d["reference_frames"] if "yaw_cam" in r]
    if not R:
        sys.exit("this record has no yaw_cam/img fields (saved before 2026-12-12 06:00) - record again with the new Studio")
    ls, rs = J.index("lsh"), J.index("rsh")
    rows, segs, cur = [], [], None
    for r in R:
        y = r["yaw_cam"]; im = r["img"]; sw = im[ls][0] - im[rs][0]
        side_on = abs(y) > 60
        order = "front" if sw > 0.01 else "back" if sw < -0.01 else "edge"
        dis = (abs(y) < 60 and order == "back") or (abs(y) > 120 and order == "front")
        rows.append((r["t"], y, order, dis))
        if side_on and cur is None: cur = [r["t"], r["t"], 0, 0]
        if side_on: cur[1] = r["t"]; cur[2] += 1; cur[3] += dis
        if not side_on and cur is not None: segs.append(cur); cur = None
    if cur: segs.append(cur)
    T = [t for t, *_ in rows]
    gaps = [(round(a, 2), round(b - a, 2)) for a, b in zip(T, T[1:]) if b - a > 0.5]
    cuts = [(round(e["t"], 2), e.get("type") or e.get("kind")) for e in d.get("events", [])
            if (e.get("type") or e.get("kind")) in ("scene_cut_or_jump", "seek", "pause", "play")]
    n = len(rows)
    out = {"record": f.name, "frames": n,
           "facing_share": {"front |yaw|<60": round(sum(abs(y) < 60 for _, y, *_ in rows) / n, 3),
                            "side 60-120": round(sum(60 <= abs(y) <= 120 for _, y, *_ in rows) / n, 3),
                            "back |yaw|>120": round(sum(abs(y) > 120 for _, y, *_ in rows) / n, 3)},
           "disagree_share": round(sum(r[3] for r in rows) / n, 3),
           "turn_segments": [{"from": round(a, 2), "to": round(b, 2), "frames": k, "disagree": m} for a, b, k, m in segs],
           "record_gaps_over_0.5s": gaps, "resets_and_player_events": cuts,
           "note": "no ground truth; disagree = the model's 3D direction and 2D shoulder order contradict (review flag only)"}
    (f.parent / "turns_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "turn_segments"}, ensure_ascii=False))
    print(f"turn segments: {len(segs)}  (written {f.parent / 'turns_report.json'})")


if __name__ == "__main__":
    main(sys.argv[1])
