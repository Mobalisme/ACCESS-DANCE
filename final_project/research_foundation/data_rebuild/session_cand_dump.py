"""Candidate dump for recorded live sessions of ANY video (diagnosis tool, 2026-12-13, E-V36).

    python session_cand_dump.py --video ../../data/raw_videos/x.mp4 ^
        --sessions orig=../../data/live_sessions/envcheck_orig adapt=../../data/live_sessions/envcheck_adapt ^
        --ckpt orig=work/opstudy_20261211_v15/ckpt/FD_seed417/final.pt adapt=work/ev35_adapt/ckpt/FD_seed417_adapt/final.pt ^
        --out work/envcheck_cand --sheet 16

Why: the live engine stores only the SELECTED joints (hpm_pose.npz).  When a joint is far from the reference we cannot
tell from that file whether the network had no evidence at the right place or the selection threw it away.  This script
repeats what motion_core.live fed to the selector and stores it:
    same frames      the original video, every frame in order (the session must have been recorded from the file with
                     --record and without --realtime, so row i of motion_raw = frame i)
    same person box  MediaPipe joints of the session with confidence >= 0.5 (hpm.multi_person.boxes_from_keypoints)
    same crop        hpm.multi_person.crop_params / batch_crops
    same candidates  top-16 sites per joint of softmax(logits)
Saved per checkpoint, <out>/<video stem>__<name>.npz (crop pixels of the 128x128 crop, unit B = 102.4 px):
    cand (N,8,16,2), prob (N,8,16), params (N,3) = x0, y0, scale, frame (N,), t (N,)
    ev_mass06, ev_mass10 (N,8)  softmax mass of ALL sites within 0.06 B / 0.10 B of the MediaPipe joint
    ev_rank (N,8)               rank (0 = best) of the strongest site within 0.06 B of the MediaPipe joint, -1 = none
    ev_peak (N,8)               largest site probability of the joint (how peaked the map is)
and once, <out>/<video stem>__common.npz: mp17 (N,17,2) image px, conf (N,17), size (W,H), fps, frame, t,
    and for each session name hpm_<name> (N,8,2) / hpmf_<name> (filtered) / state_<name>: what the live engine saved.
No image is stored in these files.  MediaPipe is a reference ESTIMATE, not ground truth.

--sheet K (optional): K frames are drawn to <out>/<video stem>__sheet.jpg for the user's own check: frames where the
MediaPipe wrist is above the shoulder and the first session's wrist is more than 0.2 B away (evenly spread in time), then
frames with the arms down and the same disagreement.  Green = MediaPipe, yellow = first session, magenta = second
session.  The sheet contains video frames, so it stays on this PC (it is not uploaded or committed).
"""
import argparse, importlib.util, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
B = 102.4
BONES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7)]


def pairs(items):
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"expected name=path, got {it}")
        k, v = it.split("=", 1); out[k] = v
    return out


def session_dir(p):
    """A session folder itself, or a folder that contains session folders (the newest one is used)."""
    p = Path(p)
    if (p / "motion_raw.adm.npz").is_file():
        return p
    s = sorted(d for d in p.iterdir() if d.is_dir() and (d / "motion_raw.adm.npz").is_file()) if p.is_dir() else []
    if not s:
        raise SystemExit(f"no session (motion_raw.adm.npz) in {p}")
    return s[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="the ORIGINAL video file the sessions were recorded from")
    ap.add_argument("--sessions", nargs="+", required=True, help="name=folder (a session folder or its parent)")
    ap.add_argument("--ckpt", nargs="+", required=True, help="name=checkpoint file")
    ap.add_argument("--kind", default="FD"); ap.add_argument("--out", required=True)
    ap.add_argument("--sheet", type=int, default=0); ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--name", default="", help="name used for the output files instead of the video file name (long names, spaces)")
    a = ap.parse_args()
    import cv2, torch
    from hpm.multi_person import crop_params, batch_crops, boxes_from_keypoints
    spec = importlib.util.spec_from_file_location("ros", HERE / "rgb_operator_study.py")
    ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stem = a.name or Path(a.video).stem

    sess = {k: session_dir(v) for k, v in pairs(a.sessions).items()}
    first = next(iter(sess.values()))
    m = np.load(first / "motion_raw.adm.npz")
    for k, sd in sess.items():                                   # every session must hold the same MediaPipe rows
        mk = np.load(sd / "motion_raw.adm.npz")
        if mk["xy"].shape != m["xy"].shape or not np.allclose(mk["xy"], m["xy"], equal_nan=True, atol=1e-6):
            raise SystemExit(f"session {k} was not recorded from the same frames as the first session")
    xy, conf, tm = m["xy"].astype(np.float64), m["conf"], m["t"]
    n_rows = len(tm)

    nets = {}
    for k, c in pairs(a.ckpt).items():
        f = out / f"{stem}__{k}.npz"
        if f.exists():
            print("exists, skip", f); continue
        net = ros.OperatorNet(a.kind); net.load_state_dict(torch.load(c, map_location="cpu")); nets[k] = net.to(dev).eval()
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {a.video}")
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    print(f"video {Path(a.video).name}: {W}x{H}, {fps:.3f} fps; session rows {n_rows}; checkpoints {list(nets)}; device {dev}", flush=True)

    rec = {k: {q: [] for q in ("cand", "prob", "ev_mass06", "ev_mass10", "ev_rank", "ev_peak")} for k in nets}
    com = {q: [] for q in ("params", "frame", "t")}
    t0 = None; dt_max = 0.0; i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i >= n_rows or (a.max_frames and i >= a.max_frames):
            break
        tv = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        t0 = tv if t0 is None else t0
        dt_max = max(dt_max, abs((tv - t0) - float(tm[i])))
        px = xy[i] * [W, H]
        okj = np.isfinite(px).all(-1) & (conf[i] >= 0.5)
        box = boxes_from_keypoints(px, okj)
        if box is None or not nets:
            continue
        par = crop_params(box)
        com["params"].append(par); com["frame"].append(i); com["t"].append(float(tm[i]))
        with torch.no_grad():
            fr = torch.from_numpy(frame[:, :, ::-1].copy()).to(dev).permute(2, 0, 1).float() / 255
            x = batch_crops(fr, [par])
            ref = torch.as_tensor((px[5:13] - [par[0], par[1]]) * par[2], dtype=torch.float32, device=dev)      # (8,2) crop px
            for k, net in nets.items():
                logits, sites = net(x, 0.)
                p = logits.softmax(-1)                                           # (1,8,S)
                pk, ik = p.topk(16, -1)
                cand = sites.gather(2, ik[..., None].expand(-1, -1, -1, 2))
                d = (sites[0] - ref[:, None]).norm(dim=-1)                        # (8,S)
                near = d <= 0.06 * B
                best_near = torch.where(near, p[0], torch.zeros_like(p[0])).max(-1).values
                rank = (p[0] > best_near[:, None]).sum(-1)
                rank = torch.where(near.any(-1), rank, torch.full_like(rank, -1))
                r = rec[k]
                r["cand"].append(cand[0].cpu().numpy().astype(np.float32)); r["prob"].append(pk[0].cpu().numpy().astype(np.float32))
                r["ev_mass06"].append((p[0] * near).sum(-1).cpu().numpy().astype(np.float32))
                r["ev_mass10"].append((p[0] * (d <= 0.10 * B)).sum(-1).cpu().numpy().astype(np.float32))
                r["ev_rank"].append(rank.cpu().numpy().astype(np.int32)); r["ev_peak"].append(p[0].max(-1).values.cpu().numpy().astype(np.float32))
        if i % 500 == 0:
            print(f"  frame {i}/{n_rows}", flush=True)
    cap.release()
    n_read = i + 1 if i < n_rows else n_rows
    print(f"frames read {n_read}, rows {n_rows}, largest time difference video vs session {dt_max * 1000:.1f} ms"
          + ("" if dt_max < 0.02 else "   <-- WARNING: the session does not look like an every-frame recording of this file"))

    fr_idx = np.array(com["frame"], int)
    for k in nets:
        f = out / f"{stem}__{k}.npz"
        np.savez_compressed(f, params=np.array(com["params"], np.float32), frame=fr_idx, t=np.array(com["t"]),
                            **{q: np.stack(v) for q, v in rec[k].items()})
        print("saved", f, {q: np.stack(v).shape for q, v in rec[k].items()}, flush=True)
        print(f"   {k}: median softmax mass within 0.06 B of the MediaPipe joint (lsh rsh lel rel lwr rwr lhip rhip):",
              [round(float(v), 3) for v in np.median(np.stack(rec[k]['ev_mass06']), 0)], flush=True)

    extra = {}
    for k, sd in sess.items():                                   # what the live engine saved, on the session's rows
        hp = sd / "hpm_pose.npz"
        if not hp.is_file():
            continue
        h = np.load(hp); idx = np.searchsorted(tm, h["t"])
        good = (idx < n_rows) & np.isclose(tm[np.minimum(idx, n_rows - 1)], h["t"], atol=1e-4)
        for name, key in (("hpm", "xy"), ("hpmf", "xy_filtered")):
            if key in h.files:
                arr = np.full((n_rows, 8, 2), np.nan, np.float32); arr[idx[good]] = h[key][good] * [W, H]; extra[f"{name}_{k}"] = arr
        if "pair_state" in h.files:
            st = np.full(n_rows, -1, np.int8); st[idx[good]] = h["pair_state"][good]; extra[f"state_{k}"] = st
        sj = sd / "session.json"
        if sj.is_file():
            extra[f"info_{k}"] = np.array(json.dumps(json.load(open(sj, encoding="utf-8")).get("hpm", {})))
    fc = out / f"{stem}__common.npz"
    np.savez_compressed(fc, mp17=(xy * [W, H]).astype(np.float32), conf=conf.astype(np.float32), t=tm, size=np.array([W, H]),
                        fps=np.array(fps), frames_read=np.array(n_read), **extra)
    print("saved", fc, flush=True)

    if a.sheet:
        names = [k for k in sess if f"hpm_{k}" in extra][:2]
        if not names:
            print("no hpm_pose.npz in the sessions: sheet skipped"); return
        mp8 = xy[:, 5:13] * [W, H]; mv = np.isfinite(mp8).all(-1) & (conf[:, 5:13] >= 0.5)
        okb = np.isfinite(xy).all(-1) & (conf >= 0.5)
        Bf = np.array([max(np.ptp((xy[r] * [W, H])[okb[r]], axis=0).max(), 1.0) * 1.16 if okb[r].sum() >= 2 else np.nan for r in range(n_rows)])
        hp0 = extra[f"hpm_{names[0]}"].astype(float)
        picks = []
        for label, cond in (("arm up", lambda j: mp8[:, j, 1] < mp8[:, j - 4, 1]), ("arm down", lambda j: mp8[:, j, 1] >= mp8[:, j - 4, 1])):
            cnd = np.zeros(n_rows, bool); which = np.zeros(n_rows, int)
            for j in (4, 5):
                far = mv[:, j] & mv[:, j - 4] & cond(j) & (np.linalg.norm(hp0[:, j] - mp8[:, j], axis=-1) > 0.2 * Bf)
                which[far & ~cnd] = j; cnd |= far
            rows = np.where(cnd)[0]; k_ = (a.sheet * 3 // 4) if label == "arm up" else a.sheet - len(picks)
            if len(rows):
                sel = rows[np.unique(np.linspace(0, len(rows) - 1, min(k_, len(rows))).round().astype(int))]
                picks += [(int(r), label, int(which[r])) for r in sel]
        picks.sort(); tiles = []; want = {r: (lab, j) for r, lab, j in picks}
        cap = cv2.VideoCapture(str(a.video)); i = -1; cols = ((60, 200, 60), (0, 215, 255), (255, 0, 255))
        while want and i < max(want):
            ok, frame = cap.read(); i += 1
            if not ok:
                break
            if i not in want:
                continue
            lab, j = want[i]; img = frame.copy(); lw = max(2, int(round(Bf[i] / 200)))
            for pts, col, vis in [(mp8[i], cols[0], mv[i])] + [(extra[f"hpm_{k}"][i], cols[1 + q], np.isfinite(extra[f"hpm_{k}"][i]).all(-1)) for q, k in enumerate(names)]:
                for a_, b_ in BONES:
                    if vis[a_] and vis[b_]:
                        cv2.line(img, tuple(int(v) for v in pts[a_]), tuple(int(v) for v in pts[b_]), col, lw, cv2.LINE_AA)
                for q in (4, 5):
                    if vis[q]:
                        cv2.circle(img, tuple(int(v) for v in pts[q]), 3 * lw, col, -1, cv2.LINE_AA)
            pj = (xy[i] * [W, H])[okb[i]]; c = (pj.min(0) + pj.max(0)) / 2; half = int(0.7 * Bf[i])
            pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT, value=(40, 40, 40))      # keep the tile square at the image border
            cx, cy = min(max(int(c[0]), 0), W) + half, min(max(int(c[1]), 0), H) + half
            tile = cv2.resize(pad[cy - half:cy + half, cx - half:cx + half], (360, 360))
            txt = f"{len(tiles) + 1}   t={tm[i]:.1f}s   {lab}   {'L' if j == 4 else 'R'} wrist"
            cv2.rectangle(tile, (0, 0), (360, 24), (0, 0, 0), -1)
            cv2.putText(tile, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        cap.release()
        if tiles:
            ncol = 4; rows_ = [np.hstack(tiles[r:r + ncol] + [np.zeros_like(tiles[0])] * (ncol - len(tiles[r:r + ncol]))) for r in range(0, len(tiles), ncol)]
            leg = np.zeros((34, rows_[0].shape[1], 3), np.uint8)
            for q, (txt, col) in enumerate([("MediaPipe", cols[0])] + [(f"our model: {k}", cols[1 + q]) for q, k in enumerate(names)]):
                cv2.putText(leg, txt, (10 + 330 * q, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
            fs = out / f"{stem}__sheet.jpg"
            cv2.imwrite(str(fs), np.vstack([leg] + rows_)); print("sheet", fs, f"({len(tiles)} frames; stays on this PC)")


if __name__ == "__main__":
    main()
