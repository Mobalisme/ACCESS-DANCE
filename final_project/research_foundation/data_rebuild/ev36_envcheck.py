"""E-V36 check of a video that is NOT from UTD (2026-12-13).  Two steps, both only read:

    python ev36_envcheck.py solo   --video V --out OUT [--model pose_landmarker_full.task]
    python ev36_envcheck.py report --video V --out OUT --sessions orig=<folder> adapt=<folder> [--dump OUT]

solo    Is this a ONE-person video?  (Project scope since 2026-12-11: Standing Solo / Seated Solo only.)
        Two frames per second are given to MediaPipe Pose Landmarker with up to 4 people (single images, so every
        sampled frame is searched again; detection threshold lowered to 0.3 and, for wide or tall frames, the
        frame is searched again in overlapping square windows, so that a second person is rather found than
        missed).  A person counts when at least 4 of the 8 upper-body joints have
        visibility >= 0.5 and the person is at least 40 % as tall as the tallest person of that frame.
        Result <OUT>/<stem>__solo.json and exit code 0 (solo) or 2 (several people in more than 5 % of the samples).
        Why: with several people MediaPipe (one person in the live engine) can switch between them and our crop
        contains the neighbours' arms, so every number below would be meaningless (seated_choreo.mp4, 2026-12-13).
report  Our model (sessions recorded by motion_core.live with --record, every frame) against MediaPipe on the same
        frames.  There is NO ground truth here: every number is AGREEMENT with MediaPipe, not accuracy, and a model
        that was trained on MediaPipe output (E-V35 'adapt') is favoured by these numbers.
        Unit B and thresholds as in E-V26 / E-V31 / E-V32 (B = 1.16 x longer side of the box around the MediaPipe joints):
          side-agree   joint closer to MediaPipe's joint of its own side than to the other side (pairs > 0.12 B apart)
          near         within 0.06 B of the MediaPipe joint          far   more than 0.2 B away
          collapse     left/right pair < 0.05 B while MediaPipe has it > 0.12 B (shoulders, elbows, wrists, hips pooled)
          together     wrists < 0.05 B while MediaPipe has them > 0.12 B;  contact kept = MediaPipe < 0.05 B and ours < 0.10 B
          arm up       MediaPipe wrist above its shoulder
        With --dump (session_cand_dump.py output): how often the network had a candidate near the MediaPipe wrist at
        all (top-16), i.e. whether a missed wrist was missing in the evidence or lost by the selection.
        Result <OUT>/<stem>__report.json and a printed table.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B = 102.4
OTH = np.array([1, 0, 3, 2, 5, 4, 7, 6])
J8 = ["lsh", "rsh", "lel", "rel", "lwr", "rwr", "lhip", "rhip"]
MP33_TO_COCO17 = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def pairs(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected name=path, got {it}")
        k, v = it.split("=", 1); out[k] = v
    return out


def session_dir(p):
    p = Path(p)
    if (p / "motion_raw.adm.npz").is_file():
        return p
    s = sorted(d for d in p.iterdir() if d.is_dir() and (d / "motion_raw.adm.npz").is_file()) if p.is_dir() else []
    if not s:
        raise SystemExit(f"no session (motion_raw.adm.npz) in {p}")
    return s[-1]


# ---------------------------------------------------------------- solo check
def solo(a):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {a.video}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); step = max(1, int(round(fps / a.per_second)))
    opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(a.model)),
                                        running_mode=vision.RunningMode.IMAGE, num_poses=4,
                                        min_pose_detection_confidence=0.3, min_pose_presence_confidence=0.3)   # sensitive on purpose
    lm = vision.PoseLandmarker.create_from_options(opts)
    wins = [(0, 0, W, H)]; sq = min(W, H)
    if max(W, H) / sq > 1.2:                    # wide or tall frame: people are small for the detector, so look again in
        L = max(W, H)                           # square windows that overlap by half
        for q in range(int(np.ceil((L - sq) / (sq / 2))) + 1):
            o = int(round(min(q * sq / 2, L - sq)))
            wins.append((o, 0, sq, sq) if W >= H else (0, o, sq, sq))
        wins = list(dict.fromkeys(wins))
    counts, times, centres, sizes = [], [], [], []
    i = -1
    while True:
        ok = cap.grab(); i += 1
        if not ok:
            break
        if i % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        people = []
        for wx, wy, ww, wh in wins:                                   # whole frame first, then square windows (small people)
            r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[wy:wy + wh, wx:wx + ww])))
            for im in r.pose_landmarks:
                xy = np.array([(im[k].x * ww + wx, im[k].y * wh + wy) for k in MP33_TO_COCO17])
                vis = np.array([(im[k].visibility if im[k].visibility is not None else 1.0) for k in MP33_TO_COCO17])
                if (vis[5:13] >= 0.5).sum() < 4:
                    continue
                v = vis >= 0.5; lo, hi = xy[v].min(0), xy[v].max(0); mg = 0.03 * min(ww, wh)
                cut = ((wx > 0 and lo[0] < wx + mg) or (wx + ww < W and hi[0] > wx + ww - mg) or
                       (wy > 0 and lo[1] < wy + mg) or (wy + wh < H and hi[1] > wy + wh - mg))
                if cut:                                               # cut by the window, not by the image: the whole-frame pass has it
                    continue
                people.append((float(np.ptp(xy[v, 1])), xy[v].mean(0)))
        if people:
            tall = max(p[0] for p in people); kept = []
            for p_ in sorted((p for p in people if p[0] >= 0.4 * tall), key=lambda p: -p[0]):
                if all(np.linalg.norm(p_[1] - q_[1]) > 0.35 * q_[0] for q_ in kept):     # the same person found twice
                    kept.append(p_)
            people = kept
            big = max(people, key=lambda p: p[0]); centres.append(big[1]); sizes.append(big[0])
        else:
            centres.append(np.array([np.nan, np.nan])); sizes.append(np.nan)
        counts.append(len(people)); times.append(i / fps)
    cap.release(); lm.close()
    counts = np.array(counts); centres = np.array(centres); sizes = np.array(sizes)
    n = len(counts)
    if not n:
        raise SystemExit("no frames read")
    share = {str(int(k)): round(float((counts == k).mean()), 4) for k in sorted(set(counts.tolist()))}      # every count that occurred
    multi = float((counts >= 2).mean()); none = float((counts == 0).mean())
    jumps = []
    for q in range(1, n):                       # the largest person moves by more than its own height between two samples
        if np.isfinite(centres[q]).all() and np.isfinite(centres[q - 1]).all() and np.linalg.norm(centres[q] - centres[q - 1]) > max(sizes[q], sizes[q - 1]):
            jumps.append(round(times[q], 1))
    verdict = "solo" if multi <= 0.05 else "several people"
    res = {"video": Path(a.video).name, "size": [W, H], "fps": round(float(fps), 3), "frames": n_total, "sampled": int(n),
           "people_per_sampled_frame": share, "share_with_2_or_more": round(multi, 4), "share_with_nobody": round(none, 4),
           "jumps_of_largest_person_s": jumps, "verdict": verdict,
           "rule": "person = >=4 of 8 upper joints with visibility >= 0.5 and >= 40 % as tall as the tallest; several people if >= 2 in more than 5 % of the samples"}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{a.stem}__solo.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"solo check  {Path(a.video).name}: {W}x{H}, {fps:.2f} fps, {n} sampled frames")
    print(f"   people per sampled frame: {share}   2 or more: {multi * 100:.1f} %   nobody: {none * 100:.1f} %")
    if jumps:
        print(f"   the largest person jumps at t = {jumps[:12]}{' ...' if len(jumps) > 12 else ''} s (scene cut or another person)")
    print(f"   VERDICT: {'no second person found - usable as a solo reference (still look at the video yourself)' if verdict == 'solo' else 'SEVERAL PEOPLE - NOT a valid reference for the solo modes'}")
    return 0 if verdict == "solo" else 2


# ---------------------------------------------------------------- report
def box_side(px, valid, margin=0.08):
    p = px[valid]
    if len(p) < 2:
        return np.nan
    return float((np.maximum(p.max(0) - p.min(0), 1.0) * (1 + 2 * margin)).max())


def side_agree(pred, k, kv):
    per, al = [], []
    for j in range(8):
        sep = kv[:, j] & kv[:, OTH[j]] & (np.linalg.norm(k[:, j] - k[:, OTH[j]], axis=-1) > 0.12 * B)
        ok = (np.linalg.norm(pred[:, j] - k[:, j], axis=-1) < np.linalg.norm(pred[:, j] - k[:, OTH[j]], axis=-1))[sep]
        per.append(round(float(ok.mean()), 4) if ok.size else None); al.append(ok)
    al = np.concatenate(al)
    return (round(float(al.mean()), 4) if al.size else None), per


def rate(x):
    x = np.asarray(x)
    return round(float(x.mean()), 4) if x.size else None


def session_numbers(sd, W, H):
    h = np.load(sd / "hpm_pose.npz"); m = np.load(sd / "motion_raw.adm.npz")
    idx = np.searchsorted(m["t"], h["t"]); n = len(m["t"])
    ok = (idx < n) & np.isclose(m["t"][np.minimum(idx, n - 1)], h["t"], atol=1e-4); idx = idx[ok]
    px = m["xy"][idx].astype(float) * [W, H]; conf = m["conf"][idx]; val = np.isfinite(px).all(-1) & (conf >= 0.5)
    Bf = np.array([box_side(px[i], val[i]) for i in range(len(idx))]); f = (B / Bf)[:, None, None]
    mp8 = px[:, 5:13] * f; mv = val[:, 5:13]
    res = {"frames": int(len(idx)), "hpm_ms_median": round(float(np.median(h["ms"][ok])), 2),
           "mediapipe_visibility": [round(float(v), 3) for v in mv.mean(0)]}
    if "pair_state" in h.files:
        res["pair_state_share_apart_together_dup"] = [round(float((h["pair_state"][ok] == k).mean()), 3) for k in (0, 1, 2)]
    up = [mv[:, j] & mv[:, j - 4] & (mp8[:, j, 1] < mp8[:, j - 4, 1]) for j in (4, 5)]
    res["arm_up_share"] = [rate(up[q][mv[:, 4 + q]]) for q in (0, 1)]
    cons = np.diff(idx) == 1; c3 = cons[:-1] & cons[1:]
    jit = lambda x: float(np.median((np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=2) / B)[c3][:, 4:6])) if c3.any() else None
    res["jitter_wrists_mediapipe"] = None if jit(mp8) is None else round(jit(mp8), 4)
    for key in ("xy", "xy_filtered"):
        if key not in h.files:
            continue
        p = h[key][ok] * [W, H] * f
        s, per = side_agree(p, mp8, mv)
        d = np.linalg.norm(p - mp8, axis=-1) / B
        fc = []
        for j in (0, 2, 4, 6):
            v = mv[:, j] & mv[:, OTH[j]]
            rd = np.linalg.norm(mp8[:, j] - mp8[:, OTH[j]], axis=-1) / B; pd = np.linalg.norm(p[:, j] - p[:, OTH[j]], axis=-1) / B
            fc.append((pd < 0.05)[v & (rd > 0.12)])
        v = mv[:, 4] & mv[:, 5]; rd = np.linalg.norm(mp8[:, 4] - mp8[:, 5], axis=-1) / B; pd = np.linalg.norm(p[:, 4] - p[:, 5], axis=-1) / B
        res[key] = {"side_agree": s, "side_agree_per_joint": per,
                    "near_all": rate((d <= 0.06)[mv]), "near_per_joint": [rate((d[:, j] <= 0.06)[mv[:, j]]) for j in range(8)],
                    "wrist_far_arm_up": [rate((d[:, 4 + q] > 0.2)[up[q]]) for q in (0, 1)],
                    "wrist_far_arm_down": [rate((d[:, 4 + q] > 0.2)[mv[:, 4 + q] & ~up[q]]) for q in (0, 1)],
                    "collapse": rate(np.concatenate(fc)), "wrists_false_together": rate((pd < 0.05)[v & (rd > 0.12)]),
                    "contact_kept": rate((pd < 0.10)[v & (rd < 0.05)]), "n_contact": int((v & (rd < 0.05)).sum()),
                    "jitter_wrists": None if jit(p) is None else round(jit(p), 4)}
    # how usable the MediaPipe track itself is as a reference
    cx = (px[:, 11] + px[:, 12]) / 2; jump = np.linalg.norm(np.diff(cx, axis=0), axis=1) > np.minimum(Bf[1:], Bf[:-1])
    outside = ((px[:, 5:13, 0] < 0) | (px[:, 5:13, 0] > W) | (px[:, 5:13, 1] < 0) | (px[:, 5:13, 1] > H)).any(1)
    ref = {"tracked_person_jumps_s": [round(float(v), 1) for v in m["t"][idx][1:][jump & cons]][:20],
           "upper_joints_outside_image_share": round(float(outside.mean()), 4),
           "hip_centre_x_range": [round(float(np.nanmin(cx[:, 0]) / W), 3), round(float(np.nanmax(cx[:, 0]) / W), 3)]}
    return res, ref


def dump_numbers(f, common):
    d = np.load(f); fr = d["frame"]; par = d["params"].astype(float)
    mp17 = common["mp17"][fr].astype(float); val = np.isfinite(mp17).all(-1) & (common["conf"][fr] >= 0.5)
    mp8 = ((mp17 - par[:, None, :2]) * par[:, None, 2:3])[:, 5:13]; mv = val[:, 5:13]
    dist = np.linalg.norm(d["cand"].astype(float) - mp8[:, :, None], axis=-1) / B
    out = {}
    for q, j in enumerate((4, 5)):
        up = mv[:, j] & mv[:, j - 4] & (mp8[:, j, 1] < mp8[:, j - 4, 1])
        for lab, mk in (("arm_up", up), ("arm_down", mv[:, j] & ~up)):
            out[f"{J8[j]}_{lab}"] = {"n": int(mk.sum()), "top1_near": rate((dist[mk, j, 0] <= 0.06)), "any_top16_near": rate((dist[mk, j].min(-1) <= 0.06)),
                                     "mass_near_median": round(float(np.median(d["ev_mass06"][mk, j])), 3) if mk.any() else None}
    return out


def report(a):
    import cv2
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {a.video}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = a.stem
    res = {"video": Path(a.video).name, "size": [W, H],
           "note": "no ground truth: agreement with MediaPipe, not accuracy; a MediaPipe-distilled model is favoured by these numbers",
           "sessions": {}, "evidence": {}}
    sj = out / f"{stem}__solo.json"
    if sj.is_file():
        res["solo_check"] = json.load(open(sj, encoding="utf-8"))
    ref = None
    for k, p in pairs(a.sessions).items():
        sd = session_dir(p); r, ref_k = session_numbers(sd, W, H); r["folder"] = str(sd); res["sessions"][k] = r; ref = ref or ref_k
    res["reference_track"] = ref
    if a.dump:
        cf = Path(a.dump) / f"{stem}__common.npz"
        if cf.is_file():
            common = np.load(cf)
            for k in pairs(a.sessions):
                f = Path(a.dump) / f"{stem}__{k}.npz"
                if f.is_file():
                    res["evidence"][k] = dump_numbers(f, common)
    json.dump(res, open(out / f"{stem}__report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    pc = lambda v: "  n/a" if v is None else f"{v * 100:5.1f}"
    print(f"\n== E-V36 report  {Path(a.video).name}  ({W}x{H})")
    sc = res.get("solo_check")
    if sc:
        print(f"   solo check: {sc['verdict'].upper()}  (2 or more people in {sc['share_with_2_or_more'] * 100:.1f} % of the sampled frames)"
              + ("   <-- NOT A VALID SOLO REFERENCE: do not use the numbers below to judge the models" if sc["verdict"] != "solo" else ""))
    if ref:
        print(f"   MediaPipe track: jumps at {ref['tracked_person_jumps_s'] or 'none'} s; upper joints outside the image in {ref['upper_joints_outside_image_share'] * 100:.1f} % of frames")
    print("   NO GROUND TRUTH: agreement with MediaPipe (%), not accuracy.  B = person box size.")
    print(f"   {'model':8s} {'frames':>6s} | {'side':>5s} {'wrL':>5s} {'wrR':>5s} | {'near':>5s} {'wrL':>5s} {'wrR':>5s} | far arm up L/R | far arm down L/R | {'coll.':>5s} {'toget.':>6s} | contact kept (n)")
    for k, r in res["sessions"].items():
        for key in ("xy", "xy_filtered"):
            if key not in r:
                continue
            x = r[key]
            print(f"   {(k if key == 'xy' else k + '+filt')[:8]:8s} {r['frames']:6d} | {pc(x['side_agree'])} {pc(x['side_agree_per_joint'][4])} {pc(x['side_agree_per_joint'][5])} | "
                  f"{pc(x['near_all'])} {pc(x['near_per_joint'][4])} {pc(x['near_per_joint'][5])} |   {pc(x['wrist_far_arm_up'][0])} {pc(x['wrist_far_arm_up'][1])}  |    {pc(x['wrist_far_arm_down'][0])} {pc(x['wrist_far_arm_down'][1])}   | "
                  f"{pc(x['collapse'])} {pc(x['wrists_false_together'])}  | {pc(x['contact_kept'])} ({x['n_contact']})")
    for k, e in res["evidence"].items():
        print(f"   evidence {k}: a top-16 candidate within 0.06 B of the MediaPipe wrist - arm up L/R {pc(e['lwr_arm_up']['any_top16_near'])} {pc(e['rwr_arm_up']['any_top16_near'])} %, "
              f"arm down {pc(e['lwr_arm_down']['any_top16_near'])} {pc(e['rwr_arm_down']['any_top16_near'])} %  (low = the network does not see the hand there; high but 'far' above = lost by the selection)")
    print("   written", out / f"{stem}__report.json")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["solo", "report"])
    ap.add_argument("--video", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=str(HERE / "pose_landmarker_full.task"))
    ap.add_argument("--per-second", type=float, default=2.0)
    ap.add_argument("--sessions", nargs="+"); ap.add_argument("--dump", default="")
    ap.add_argument("--name", default="", help="name used for the output files instead of the video file name")
    a = ap.parse_args()
    a.stem = a.name or Path(a.video).stem
    sys.exit(solo(a) if a.mode == "solo" else report(a))


if __name__ == "__main__":
    main()
