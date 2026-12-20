"""RT-V01b: run the live engine (MediaPipe Tasks + our HPM-Pose) on many real videos and compare them.

    python -m motion_core.rt_batch                       # list the videos it would run (nothing is run)
    python -m motion_core.rt_batch --run                 # run them, then analyse
    python -m motion_core.rt_batch --analyse-only        # re-analyse sessions already recorded

Video sets (public datasets already on this PC, research use, nothing is uploaded anywhere):
    utd   UTD-MHAD, standing, full body, 27 actions x subjects s1,s6 (trial t1)       -> 54 videos
    ipn   IPN Hand, seated close-up webcam, hips usually out of frame (first N videos, first M frames)

What it measures, per video and per set:
    - timing: MediaPipe inference (CPU), our HPM (GPU, on the MediaPipe person box), whole frame; P95
    - MediaPipe person-found rate, HPM frames
    - agreement between HPM and MediaPipe for the 8 shared upper-body joints
      (MediaPipe is NOT ground truth: this is agreement, not accuracy)
    - left/right wrist collapse of HPM (both wrists predicted on the same spot while MediaPipe keeps them apart)
    - jitter: frame-to-frame acceleration of each model's raw output (no filter)
      (MediaPipe Tasks in video mode already smooths over time inside the model, so its jitter is lower by design;
       HPM sees each frame alone. Read the jitter numbers as 'how much a filter has to do', not as model quality)
    - an overlay sheet of the 2 most-disagreeing frames + 1 typical frame per video (green MediaPipe, red HPM)

Each video gets its own output folder under data/live_sessions/rt_v01b_<date>/<set>/<video>/ so nothing
already recorded is touched; a video whose folder already has a session is skipped (resume).
"""
import argparse, csv, json, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DR = ROOT / "research_foundation" / "data_rebuild"
UTD = ROOT / "data" / "capture_videos" / "public" / "utd_mhad" / "RGB" / "RGB"
IPN = ROOT / "data" / "capture_videos" / "public" / "ipn_hand" / "videos01" / "videos"
RIGHTS = {"utd": "UTD-MHAD (Chen, Jafari, Kehtarnavaz, ICIP 2015), research use",
          "ipn": "IPN Hand CC BY 4.0 (Benitez-Garcia et al., ICPR 2020)"}
POSTURE = {"utd": "standing", "ipn": "seated"}
J8 = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip"]
MP8 = list(range(5, 13))          # the same joints in the COCO-17 order of motion_raw
BONES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7)]


def video_list(a):
    vids = []
    if "utd" in a.sets:
        for act in range(1, 28):
            for s in a.utd_subjects:
                for tr in a.utd_trials:                           # trial 1 was used for every experiment up to E-V32; 2-4 are unseen takes
                    p = UTD / f"a{act}_s{s}_t{tr}_color.avi"
                    if p.is_file():
                        vids.append(("utd", p))
    if "ipn" in a.sets and IPN.is_dir():
        for p in sorted(IPN.glob("*.avi"))[:a.ipn_videos]:
            vids.append(("ipn", p))
    return vids


def safe_name(p):
    return "".join(c if c.isalnum() or c in "_-." else "_" for c in p.stem)


def session_of(folder):
    s = [d for d in folder.iterdir() if d.is_dir() and (d / "session.json").is_file()] if folder.is_dir() else []
    return sorted(s)[-1] if s else None


def run_one(a, kind, p, folder):
    cmd = [sys.executable, "-m", "motion_core.live", "--source", str(p), "--model", str(a.model),
           "--hpm-ckpt", str(a.hpm_ckpt), "--hpm-kind", a.hpm_kind, "--hpm-device", a.hpm_device,
           "--posture", POSTURE[kind], "--record", "--no-window", "--out", str(folder),
           "--source-type", "public_dataset", "--rights", RIGHTS[kind], "--allowed-use", "research"]
    if kind == "ipn" and a.ipn_frames:
        cmd += ["--max-frames", str(a.ipn_frames)]
    if a.realtime:
        cmd += ["--realtime"]
    if a.hpm_select != "top1":
        cmd += ["--hpm-select", a.hpm_select]
    if a.hpm_kappa is not None:
        cmd += ["--hpm-kappa", str(a.hpm_kappa)]
    if a.hpm_beta is not None:
        cmd += ["--hpm-beta", str(a.hpm_beta)]
    if a.hpm_filter != "auto":
        cmd += ["--hpm-filter", a.hpm_filter]
    if a.hpm_box != "full":
        cmd += ["--hpm-box", a.hpm_box]
    if a.hpm_no_limb:
        cmd += ["--hpm-no-limb"]
    if a.hpm_flip:
        cmd += ["--hpm-flip"]
    if a.hpm_filter_min_cutoff is not None:
        cmd += ["--hpm-filter-min-cutoff", str(a.hpm_filter_min_cutoff)]
    if a.hpm_filter_beta is not None:
        cmd += ["--hpm-filter-beta", str(a.hpm_filter_beta)]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [l for l in (r.stdout + r.stderr).splitlines() if l and not l.startswith(("W0000", "INFO", "WARNING"))][-3:]
    return r.returncode, round(time.time() - t0, 1), tail


def _nanmed(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def _pct(x, q):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else None


def analyse(sd, min_conf=0.5):
    import cv2
    s = json.load(open(sd / "session.json", encoding="utf-8"))
    m = np.load(sd / "motion_raw.adm.npz")
    perf = np.genfromtxt(sd / "perf.csv", delimiter=",", names=True)
    n_frames = len(perf)
    cap = cv2.VideoCapture(str(sd / "video.mp4"))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    mp_any = (m["conf"][:, MP8] >= min_conf).any(1)
    out = {"session": sd.name, "frames": n_frames, "size": [W, H],
           "mp_infer_ms": _nanmed(perf["infer_ms"]), "mp_infer_p95": _pct(perf["infer_ms"], 95),
           "total_ms": _nanmed(perf["total_ms"]), "total_p95": _pct(perf["total_ms"], 95),
           "proc_fps": round(1000.0 / _nanmed(perf["total_ms"]), 1) if _nanmed(perf["total_ms"]) else None,
           "mp_found_rate": float(mp_any.mean()) if len(mp_any) else 0.0}
    hp_path = sd / "hpm_pose.npz"
    if not hp_path.is_file():
        out["hpm_frames"] = 0
        return out, None
    h = np.load(hp_path)
    idx = np.searchsorted(m["t"], h["t"])
    ok = (idx < len(m["t"])) & np.isclose(m["t"][np.minimum(idx, len(m["t"]) - 1)], h["t"], atol=1e-4)
    idx, ht = idx[ok], np.nonzero(ok)[0]
    hp = h["xy"][ht] * [W, H]
    mp = m["xy"][idx][:, MP8].astype(float) * [W, H]
    mv = m["conf"][idx][:, MP8] >= min_conf
    out.update({"hpm_frames": int(len(ht)), "hpm_ms": _nanmed(h["ms"]), "hpm_p95": _pct(h["ms"], 95)})
    sw = np.linalg.norm(mp[:, 0] - mp[:, 1], axis=1); sw[~(mv[:, 0] & mv[:, 1])] = np.nan
    torso = np.linalg.norm((mp[:, 0] + mp[:, 1]) / 2 - (mp[:, 6] + mp[:, 7]) / 2, axis=1)
    torso[~mv.all(1)] = np.nan
    sw_v, torso_v = _nanmed(sw), _nanmed(torso)
    hips_in = float((mv[:, 6] & mv[:, 7]).mean()) if len(mv) else 0.0
    d = np.linalg.norm(hp - mp, axis=2); d[~mv] = np.nan
    out.update({"shoulder_width_px": sw_v, "torso_px": torso_v, "mp_hips_visible_rate": hips_in,
                "joint_coverage": float(mv.mean()) if mv.size else 0.0})
    # torso is the main scale when the hips are in view; shoulder width otherwise (IPN close-ups)
    scale, scale_name = (torso_v, "torso") if (torso_v and hips_in >= 0.5) else (sw_v, "shoulder_width")
    out["scale"] = scale_name
    if not scale:
        return out, None
    dn = d / scale
    out["agree_median"] = _nanmed(dn)
    out["agree_p90"] = _pct(dn, 90)
    out["disagree_rate_0.2"] = float(np.nanmean(dn > 0.2)) if np.isfinite(dn).any() else None
    out["agree_per_joint"] = {J8[j]: _nanmed(dn[:, j]) for j in range(8)}
    # HPM left/right wrist collapse: HPM wrists < 0.15 sw apart, MediaPipe wrists > 0.5 sw apart
    if sw_v:
        hw = np.linalg.norm(hp[:, 4] - hp[:, 5], axis=1) / sw_v
        mw = np.linalg.norm(mp[:, 4] - mp[:, 5], axis=1) / sw_v
        both = mv[:, 4] & mv[:, 5] & (mw > 0.5)
        out["hpm_wrist_collapse_rate"] = float((hw[both] < 0.15).mean()) if both.any() else None
    # jitter: |x[t+1] - 2x[t] + x[t-1]| on raw outputs, consecutive frames only, same joints for both models
    if len(ht) >= 3:
        cons = (np.diff(idx) == 1)
        c3 = cons[:-1] & cons[1:]
        def acc(x):
            return np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=2)
        vv = mv[2:] & mv[1:-1] & mv[:-2]
        ah, am = acc(hp) / scale, acc(mp) / scale
        ah[~vv] = np.nan; am[~vv] = np.nan
        ah, am = ah[c3], am[c3]
        out["jitter_hpm"] = _nanmed(ah); out["jitter_mp"] = _nanmed(am)
    # frames for the overlay sheet
    fm = np.nanmean(dn, 1) if np.isfinite(dn).any() else np.full(len(dn), np.nan)
    pick = []
    order = [i for i in np.argsort(-np.nan_to_num(fm, nan=-1)) if np.isfinite(fm[i])]
    for i in order:
        if all(abs(i - j) > 5 for j in pick):
            pick.append(int(i))
        if len(pick) == 2:
            break
    med = [i for i in np.argsort(np.nan_to_num(np.abs(fm - _nanmed(fm)), nan=9e9)) if np.isfinite(fm[i])][:1] if pick else []
    frames = [(int(idx[i]), hp[i], mp[i], mv[i], float(fm[i]), tag) for i, tag in
              [(p_, "worst") for p_ in pick] + [(int(q), "typical") for q in med]]
    return out, frames


def draw_sheet(sd, frames, title, path):
    import cv2
    cap = cv2.VideoCapture(str(sd / "video.mp4"))
    tiles = []
    for fi, hp, mp, mv, err, tag in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if not ok:
            continue
        for pts, col, vis in ((mp, (60, 200, 60), mv), (hp, (40, 40, 230), np.ones(8, bool))):
            for a_, b_ in BONES:
                if vis[a_] and vis[b_]:
                    cv2.line(img, tuple(int(v) for v in pts[a_]), tuple(int(v) for v in pts[b_]), col, 2, cv2.LINE_AA)
            for j in range(8):
                if vis[j]:
                    cv2.circle(img, tuple(int(v) for v in pts[j]), 4, col, -1, cv2.LINE_AA)
        cv2.putText(img, f"frame {fi}  {tag}  mean diff {err:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1]))))
    cap.release()
    if not tiles:
        return False
    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
    sheet = np.hstack(tiles)
    head = np.zeros((30, sheet.shape[1], 3), np.uint8)
    cv2.putText(head, title + "   green = MediaPipe, red = HPM", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def summarise(rows):
    keys = ["mp_infer_ms", "hpm_ms", "hpm_p95", "total_ms", "total_p95", "proc_fps", "mp_found_rate",
            "agree_median", "agree_p90", "disagree_rate_0.2", "hpm_wrist_collapse_rate", "jitter_hpm", "jitter_mp"]
    out = {}
    for kind in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == kind and r.get("status") == "ok"]
        g = {"videos": len(rs), "frames": int(sum(r.get("frames", 0) for r in rs))}
        for k in keys:
            g[k + "_median_of_videos"] = _nanmed([r.get(k) if r.get(k) is not None else np.nan for r in rs])
        g["agree_per_joint_median_of_videos"] = {j: _nanmed([(r.get("agree_per_joint") or {}).get(j) or np.nan for r in rs]) for j in J8}
        g["scale"] = sorted({r.get("scale") for r in rs if r.get("scale")})
        out[kind] = g
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="actually run the videos (default: only list them)")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--sets", nargs="+", default=["utd", "ipn"], choices=["utd", "ipn"])
    ap.add_argument("--utd-subjects", nargs="+", type=int, default=[1, 6])
    ap.add_argument("--utd-trials", nargs="+", type=int, default=[1], help="UTD takes (1-4); every experiment up to E-V32 used take 1 only")
    ap.add_argument("--ipn-videos", type=int, default=10)
    ap.add_argument("--ipn-frames", type=int, default=450, help="IPN videos are long; first N frames (450 = 15 s)")
    ap.add_argument("--realtime", action="store_true", help="play each video at its own speed like a camera (frames skipped if late)")
    ap.add_argument("--model", default=str(DR / "pose_landmarker_full.task"))
    ap.add_argument("--hpm-ckpt", default=str(DR / "work" / "opstudy_20261211_v15" / "ckpt" / "FD_seed416" / "final.pt"))
    ap.add_argument("--hpm-kind", default="FD")
    ap.add_argument("--hpm-device", default="cuda")
    ap.add_argument("--hpm-select", default="top1", choices=["top1", "structure", "track"],
                    help="track = E-V30/31/32 (see motion_core.live); --hpm-ckpt may then list several checkpoints separated by commas")
    ap.add_argument("--hpm-kappa", type=float, default=None, help="passed to live.py with --hpm-select track")
    ap.add_argument("--hpm-beta", type=float, default=None, help="passed to live.py with --hpm-select track")
    ap.add_argument("--hpm-filter", default="auto", choices=["auto", "one_euro", "none"], help="passed to live.py")
    ap.add_argument("--hpm-box", default="full", choices=["full", "upper"], help="passed to live.py (upper = zoom on the upper body, E-V33)")
    ap.add_argument("--hpm-no-limb", action="store_true", help="passed to live.py")
    ap.add_argument("--hpm-flip", action="store_true", help="passed to live.py (E-V39 mirrored pass)")
    ap.add_argument("--hpm-filter-min-cutoff", type=float, default=None, help="passed to live.py")
    ap.add_argument("--hpm-filter-beta", type=float, default=None, help="passed to live.py")
    ap.add_argument("--out", default=str(ROOT / "data" / "live_sessions" / f"rt_v01b_{datetime.now():%Y%m%d}"))
    a = ap.parse_args()
    out = Path(a.out)
    vids = video_list(a)
    print(f"{len(vids)} videos: " + ", ".join(f"{k} {sum(1 for v in vids if v[0] == k)}" for k in a.sets) + f"  -> {out}")
    if not vids:
        sys.exit("no videos found (check data/capture_videos/public)")
    if not (a.run or a.analyse_only):
        for k, p in vids[:5]:
            print("  ", k, p.name)
        print("   ...\nLIST ONLY - nothing was run.  Add --run to run them (about 5-10 s per UTD video, 30-40 s per IPN video).")
        return
    if a.run:
        for f in [a.model] + [c.strip() for c in str(a.hpm_ckpt).split(",") if c.strip()]:
            if not Path(f).is_file():
                sys.exit(f"missing {f}")
    rows = []
    for i, (kind, p) in enumerate(vids, 1):
        folder = out / kind / safe_name(p)
        sd = session_of(folder)
        row = {"set": kind, "video": p.name, "posture": POSTURE[kind]}
        if sd is None and a.run:
            folder.mkdir(parents=True, exist_ok=True)
            rc, sec, tail = run_one(a, kind, p, folder)
            sd = session_of(folder)
            print(f"[{i}/{len(vids)}] {kind} {p.name}: rc={rc} {sec}s " + (tail[-1] if tail else ""))
            row.update({"rc": rc, "run_s": sec})
            if rc != 0 or sd is None:
                row.update({"status": "FAILED", "log": tail}); rows.append(row); continue
        elif sd is None:
            row["status"] = "not run"; rows.append(row); continue
        try:
            res, frames = analyse(sd)
            row.update(res); row["status"] = "ok"
            if frames:
                draw_sheet(sd, frames, f"{kind} {p.name}", sd / "hpm_vs_mediapipe.jpg")
        except Exception as e:                                  # keep going, but report it
            row.update({"status": "analysis error", "error": repr(e)})
        rows.append(row)
        if row["status"] == "ok":
            print(f"    agree {row.get('agree_median') or float('nan'):.3f} {row.get('scale')}  "
                  f"MP {row['mp_infer_ms']:.1f} ms  HPM {row.get('hpm_ms') or float('nan'):.1f} ms  "
                  f"MP found {row['mp_found_rate']:.2f}")
    summ = summarise(rows)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"at": datetime.now().isoformat(timespec="seconds"), "model": Path(a.model).name, "hpm_ckpt": a.hpm_ckpt,
            "hpm_kind": a.hpm_kind, "hpm_device": a.hpm_device, "hpm_select": a.hpm_select, "hpm_kappa": a.hpm_kappa, "hpm_beta": a.hpm_beta, "hpm_filter": a.hpm_filter, "hpm_box": a.hpm_box, "realtime": a.realtime,
            "note": "agreement with MediaPipe, not accuracy (no ground truth); MediaPipe on CPU, HPM on the MediaPipe box",
            "failed": [r["video"] for r in rows if r.get("status") != "ok"]}
    with open(out / "rt_v01b_summary.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summ, "videos": rows}, f, ensure_ascii=False, indent=1)
    flat = ["set", "video", "status", "frames", "mp_found_rate", "mp_infer_ms", "hpm_ms", "hpm_p95", "total_ms", "total_p95",
            "proc_fps", "scale", "agree_median", "agree_p90", "disagree_rate_0.2", "hpm_wrist_collapse_rate", "jitter_hpm", "jitter_mp", "session"]
    with open(out / "rt_v01b_videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(flat)
        for r in rows:
            w.writerow([("" if r.get(k) is None else (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k))) for k in flat])
    print(json.dumps(summ, indent=1))
    bad = meta["failed"]
    print(f"saved {out / 'rt_v01b_summary.json'}" + (f"   NOT OK: {len(bad)} videos {bad[:5]}" if bad else ""))
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
