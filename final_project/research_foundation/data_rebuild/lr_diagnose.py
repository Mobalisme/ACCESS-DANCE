"""E-V25: why does HPM put the still arm's elbow/wrist on the moving arm?  (left/right confusion on real video)

Runs on the RT-V01b sessions (data/live_sessions/rt_v01b_<date>/utd/...): the original UTD video, the
MediaPipe keypoints the live engine recorded, and the HPM output it recorded.

    python lr_diagnose.py --sessions ../../data/live_sessions/rt_v01b_20261212 --ckpt work/opstudy_20261211_v15/ckpt/FD_seed416/final.pt

Checks, in order (each answers one question; nothing here trains or tunes anything):
  C0 path    crop: our GPU crop (grid_sample) == the training crop (cv2.warpAffine)?  crop->frame->crop round trip?
  A  replay  re-running HPM on the same frames and boxes gives the recorded output?  (frame sync, joint order, box)
  B  order   frames one at a time in shuffled order == in order?  (HPM has no state: any difference = a path bug)
  C  flip    mirrored crop -> unmirror + swap left/right: does HPM agree with itself?  joint index check against MP
  D  top-K   for each joint, is a candidate near the reference among HPM's top-16 sites?
             top-1 far + a top-16 candidate near  -> selection failure (right point generated, not chosen)
             top-1 far + no top-16 candidate near -> generation failure
             top-1 near the reference of the OTHER side's joint -> 'pulled to the other side'

Reference = MediaPipe Pose Landmarker (conf >= 0.5), NOT ground truth.  Distances are in torso lengths
(MediaPipe shoulder-mid to hip-mid, median per video); 'near' = within --near (default 0.15 torso).
Output: <sessions>/lr_diagnose/{lr_diagnose.json, review_error_frames.jpg, review_contact_frames.jpg}
"""
import argparse, importlib.util, json, sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hpm.multi_person import crop_params, batch_crops, boxes_from_keypoints, JOINTS   # noqa: E402

MP8 = list(range(5, 13))
FLIP = [1, 0, 3, 2, 5, 4, 7, 6]
OTHER = FLIP
BONES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7)]
ACTIONS = {1: "swipe left", 2: "swipe right", 3: "wave", 4: "clap", 5: "throw", 6: "arm cross", 7: "basketball shoot",
           8: "draw x", 9: "draw circle cw", 10: "draw circle ccw", 11: "draw triangle", 12: "bowling", 13: "boxing",
           14: "baseball swing", 15: "tennis swing", 16: "arm curl", 17: "tennis serve", 18: "push", 19: "knock",
           20: "catch", 21: "pickup throw", 22: "jog", 23: "walk", 24: "sit to stand", 25: "stand to sit", 26: "lunge", 27: "squat"}


def load_net(ckpt, kind, device):
    spec = importlib.util.spec_from_file_location("ros", HERE / "rgb_operator_study.py")
    ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)
    net = ros.OperatorNet(kind)
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return net.to(device).eval()


def read_frames(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f[:, :, ::-1].copy())          # RGB, exactly as live.py passes it to HPM
    return out


@torch.no_grad()
def run(net, device, frames, boxes, order, flip=False, k=16):
    """One crop per frame (batch of 1, like the live engine).  Returns per frame: top-1 (8,2) frame px,
    top-k (8,k,2) frame px, top-k prob (8,k)."""
    res = {}
    for i in order:
        fr = torch.from_numpy(frames[i]).to(device).permute(2, 0, 1).float() / 255
        p = crop_params(boxes[i])
        x = batch_crops(fr, [p])
        if flip:
            x = x.flip(-1)
        logits, sites = net(x, 0.)
        prob = logits.softmax(-1)[0]                                   # (8, S)
        pk, ik = prob.topk(k, -1)
        pos = sites[0].gather(1, ik[..., None].expand(-1, -1, 2))      # (8, k, 2) crop px
        if flip:                                                       # training convention: x' = 128 - x, swap l/r
            pos = pos.clone(); pos[..., 0] = 128 - pos[..., 0]
            pos, pk = pos[FLIP], pk[FLIP]
        pos = pos.cpu().numpy() / p[2] + np.array([p[0], p[1]], np.float32)
        res[i] = (pos[:, 0], pos, pk.cpu().numpy())
    return res


def crop_check(frames, boxes, device):
    """C0: GPU crop == training crop (cv2.warpAffine, same transform) and the coordinate round trip."""
    diffs, trip = [], []
    for i in range(0, len(frames), max(1, len(frames) // 5)):
        x0, y0, s = crop_params(boxes[i])
        T = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
        ref = cv2.warpAffine(frames[i], T, (128, 128), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        fr = torch.from_numpy(frames[i]).to(device).permute(2, 0, 1).float() / 255
        g = batch_crops(fr, [(x0, y0, s)])[0].permute(1, 2, 0).cpu().numpy()
        inner = (slice(2, -2), slice(2, -2))
        diffs.append(float(np.abs(g[inner] - ref[inner]).mean()))
        pts = np.random.default_rng(i).uniform(0, 128, (20, 2)).astype(np.float32)
        back = (pts / s + [x0, y0] - [x0, y0]) * s
        trip.append(float(np.abs(back - pts).max()))
    return {"crop_mean_abs_diff_0to1": float(np.mean(diffs)), "roundtrip_max_px": float(np.max(trip))}


MP33_TO_COCO17 = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def mediapipe_fresh(frames, model):
    """Run MediaPipe Pose Landmarker (VIDEO mode, 15 fps) on the frames -> (n,17,2) px, (n,17) visibility."""
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO, num_poses=1))
    H, W = frames[0].shape[:2]
    px = np.full((len(frames), 17, 2), np.nan, np.float32); conf = np.zeros((len(frames), 17), np.float32)
    for i, f in enumerate(frames):
        r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f)), int(i * 1000 / 15))
        if r.pose_landmarks:
            L = r.pose_landmarks[0]
            px[i] = [[L[k].x * W, L[k].y * H] for k in MP33_TO_COCO17]
            conf[i] = [L[k].visibility for k in MP33_TO_COCO17]
    lm.close()
    return px, conf


def video_diag(sd, avi, net, device, near, rng, mirror=False, mp_model=None):
    """mirror / mp_model: re-run MediaPipe here (on the mirrored frames if mirror) instead of using the recording;
    the replay check A then has nothing recorded to compare with and is skipped."""
    m = np.load(sd / "motion_raw.adm.npz"); h = np.load(sd / "hpm_pose.npz")
    frames = read_frames(avi)
    if mirror:
        frames = [np.ascontiguousarray(f[:, ::-1]) for f in frames]
    H, W = frames[0].shape[:2]
    n = min(len(frames), len(m["t"]))
    idx_h = np.rint(h["t"] * 15).astype(int)                         # UTD 15 fps, offline: frame i <-> t = i/15
    if not np.allclose(m["t"][:n], np.arange(n) / 15, atol=1e-3):
        raise RuntimeError("frame/time mapping is not i/15")
    if mp_model:
        px, conf = mediapipe_fresh(frames[:n], mp_model)
        idx_h = np.arange(n)
    else:
        px = m["xy"][:, :, :2].astype(np.float32) * [W, H]
        conf = m["conf"]
    boxes = {}
    for i in range(n):
        b = boxes_from_keypoints(px[i], np.isfinite(px[i]).all(-1) & (conf[i] >= 0.5))
        if b is not None:
            boxes[i] = b
    keep = [i for i in idx_h if i in boxes and i < n]
    out = {"frames": len(keep)}
    out["C0"] = crop_check(frames, boxes, device) if keep else None
    # A: replay in order
    A = run(net, device, frames, boxes, keep)
    if mp_model:
        out["A_replay_max_px"] = out["A_replay_median_px"] = None
    else:
        rec = {i: h["xy"][j] * [W, H] for j, i in enumerate(idx_h) if i in A}
        dA = np.array([np.abs(A[i][0] - rec[i]).max() for i in keep])
        out["A_replay_max_px"] = float(dA.max()); out["A_replay_median_px"] = float(np.median(dA))
        # where the replay differs, is it a near-tie between the top two sites (CPU/GPU rounding)?
        ties = [float(A[i][2][:, 0].min() - A[i][2][:, 1].max()) for i in keep if np.abs(A[i][0] - rec[i]).max() > 1]
        out["A_replay_frames_gt1px"] = len(ties)
    # B: shuffled order, one frame at a time
    sh = list(keep); rng.shuffle(sh)
    B = run(net, device, frames, boxes, sh)
    out["B_order_max_px"] = float(max(np.abs(B[i][0] - A[i][0]).max() for i in keep))
    # reference
    ref = px[:, MP8]; rv = conf[:, MP8] >= 0.5
    torso = np.linalg.norm((ref[:, 0] + ref[:, 1]) / 2 - (ref[:, 6] + ref[:, 7]) / 2, axis=1)
    torso[~rv.all(1)] = np.nan
    T = float(np.nanmedian(torso[keep]))
    out["torso_px"] = T
    # C: flip self-consistency + joint index check
    Cf = run(net, device, frames, boxes, keep, flip=True)
    fd = np.array([np.linalg.norm(Cf[i][0] - A[i][0], axis=1) / T for i in keep])            # (F, 8)
    out["C_flip_disagree_median"] = {JOINTS[j]: float(np.median(fd[:, j])) for j in range(8)}
    out["C_flip_disagree_rate_gt_near"] = {JOINTS[j]: float((fd[:, j] > near).mean()) for j in range(8)}
    sh_same, sh_other = [], []
    for i in keep:
        if rv[i, 0] and rv[i, 1]:
            for j, o in ((0, 1), (1, 0)):
                sh_same.append(np.linalg.norm(A[i][0][j] - ref[i, j])); sh_other.append(np.linalg.norm(A[i][0][j] - ref[i, o]))
    out["C_shoulder_index_ok_rate"] = float(np.mean(np.array(sh_same) < np.array(sh_other))) if sh_same else None
    # D: top-K
    rows = []
    for i in keep:
        top1, topk, pk = A[i]; tf = Cf[i][0]
        for j in range(8):
            if not rv[i, j]:
                continue
            e1 = np.linalg.norm(top1[j] - ref[i, j]) / T
            ek = np.linalg.norm(topk[j] - ref[i, j], axis=1) / T
            hit = np.nonzero(ek <= near)[0]
            o = OTHER[j]
            to_other = rv[i, o] and np.linalg.norm(top1[j] - ref[i, o]) / T <= near
            dup = np.linalg.norm(top1[j] - top1[o]) / T <= near                 # both HPM joints on one spot
            ref_close = rv[i, o] and np.linalg.norm(ref[i, j] - ref[i, o]) / T <= near   # true contact per MP
            rows.append(dict(f=int(i), j=j, e1=float(e1), best_k=float(ek.min()), hit_rank=int(hit[0]) if len(hit) else -1,
                             p_top1=float(pk[j, 0]), p_hit=float(pk[j, hit[0]]) if len(hit) else 0.0,
                             to_other=bool(to_other), dup=bool(dup), ref_close=bool(ref_close),
                             flip_e1=float(np.linalg.norm(tf[j] - ref[i, j]) / T)))
    out["rows"] = rows
    out["_A"] = A; out["_ref"] = ref; out["_rv"] = rv; out["_frames"] = frames
    return out


def summarise(rows, near):
    def block(rs):
        rs = list(rs)
        if not rs:
            return None
        e1 = np.array([r["e1"] for r in rs]); wrong = e1 > near
        sel = np.array([r["hit_rank"] > 0 for r in rs])        # a candidate other than top-1 is near
        gen = np.array([r["hit_rank"] < 0 for r in rs])
        oth = np.array([r["to_other"] for r in rs]); dup = np.array([r["dup"] for r in rs])
        rc = np.array([r["ref_close"] for r in rs]); fe = np.array([r["flip_e1"] for r in rs])
        return {"n": len(rs), "top1_near_rate": float((~wrong).mean()), "top16_near_rate": float((~gen).mean()),
                "wrong": int(wrong.sum()),
                "of_wrong_selection_failure": float(sel[wrong].mean()) if wrong.any() else None,
                "of_wrong_generation_failure": float(gen[wrong].mean()) if wrong.any() else None,
                "of_wrong_pulled_to_other_side": float(oth[wrong].mean()) if wrong.any() else None,
                "of_wrong_duplicate_with_other_side": float(dup[wrong].mean()) if wrong.any() else None,
                "of_wrong_hit_rank_median": float(np.median([r["hit_rank"] for r, w in zip(rs, wrong) if w and r["hit_rank"] > 0])) if (wrong & sel).any() else None,
                "of_wrong_flip_fixes": float((fe[wrong] <= near).mean()) if wrong.any() else None,
                "dup_rate_all": float(dup.mean()), "dup_when_reference_also_close": float(dup[rc].mean()) if rc.any() else None,
                "dup_when_reference_apart": float(dup[~rc].mean()) if (~rc).any() else None}
    return {"all": block(rows), **{JOINTS[j]: block(r for r in rows if r["j"] == j) for j in range(8)}}


def sheet(items, path, title):
    tiles = []
    for fr, hp, mp, mv, label in items[:12]:
        img = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        for pts, col, vis in ((mp, (60, 200, 60), mv), (hp, (40, 40, 230), np.ones(8, bool))):
            for a, b in BONES:
                if vis[a] and vis[b]:
                    cv2.line(img, tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b]), col, 2, cv2.LINE_AA)
            for j in range(8):
                if vis[j]:
                    cv2.circle(img, tuple(int(v) for v in pts[j]), 4, col, -1, cv2.LINE_AA)
        x0 = max(0, min(int(np.nanmin(mp[:, 0])) - 120, img.shape[1] - 360))
        tile = cv2.resize(img[:, x0:x0 + 360] if img.shape[1] > 360 else img, (300, 400))
        cv2.putText(tile, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return False
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
    head = np.zeros((28, grid.shape[1], 3), np.uint8)
    cv2.putText(head, title + "   green = MediaPipe (reference, not ground truth), red = HPM", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--videos", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "RGB" / "RGB"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--kind", default="FD")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--near", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mp-model", default="", help="re-run MediaPipe Tasks with this .task instead of using the recording")
    ap.add_argument("--mirror", action="store_true", help="mirror every frame left-right first (needs --mp-model)")
    ap.add_argument("--tag", default="", help="output folder suffix, e.g. _mirror")
    a = ap.parse_args()
    if a.mirror and not a.mp_model:
        sys.exit("--mirror needs --mp-model (MediaPipe must be re-run on the mirrored frames)")
    torch.manual_seed(0); rng = np.random.default_rng(0)
    root = Path(a.sessions) / "utd"
    net = load_net(a.ckpt, a.kind, a.device)
    per, allrows, err_items, contact_items = {}, [], [], []
    vids = sorted(p for p in root.iterdir() if p.is_dir())
    if a.limit:
        vids = vids[:a.limit]
    for vd in vids:
        sds = sorted(d for d in vd.iterdir() if (d / "hpm_pose.npz").is_file() and (d / "motion_raw.adm.npz").is_file())
        avi = Path(a.videos) / (vd.name + ".avi")
        if not sds or not avi.is_file():
            continue
        try:
            d = video_diag(sds[-1], avi, net, a.device, a.near, rng, a.mirror, a.mp_model or None)
        except Exception as e:
            per[vd.name] = {"error": repr(e)}; print(vd.name, "ERROR", e); continue
        act = int(vd.name.split("_")[0][1:])
        for r in d["rows"]:
            r["video"] = vd.name; r["action"] = act
        allrows += d["rows"]
        s = summarise(d["rows"], a.near)
        per[vd.name] = {k: v for k, v in d.items() if not k.startswith("_") and k != "rows"} | {"action": ACTIONS.get(act), "summary_all": s["all"]}
        A, ref, rv, frames = d["_A"], d["_ref"], d["_rv"], d["_frames"]
        worst = sorted({r["f"] for r in d["rows"] if r["e1"] > a.near and r["to_other"]},
                       key=lambda f: -max(r["e1"] for r in d["rows"] if r["f"] == f))[:1]
        for f in worst:
            err_items.append((frames[f], A[f][0], ref[f], rv[f], f"{vd.name[:-6]} f{f} pulled"))
        if act in (4, 6):        # clap, arm cross: true wrist contact cases for review
            cf = [r["f"] for r in d["rows"] if r["j"] == 4 and r["ref_close"]]
            if cf:
                f = cf[len(cf) // 2]
                contact_items.append((frames[f], A[f][0], ref[f], rv[f], f"{vd.name[:-6]} f{f} {ACTIONS[act]}"))
        print(f"{vd.name}: frames {d['frames']}  A replay max {d['A_replay_max_px']}px  B order max {d['B_order_max_px']:.4f}px  "
              f"crop diff {d['C0']['crop_mean_abs_diff_0to1']:.4f}  shoulder index ok {d['C_shoulder_index_ok_rate']}  "
              f"top1 near {s['all']['top1_near_rate']:.2f} top16 near {s['all']['top16_near_rate']:.2f}")
    out = Path(a.sessions) / ("lr_diagnose" + a.tag); out.mkdir(exist_ok=True)
    summ = summarise(allrows, a.near)
    by_action = {}
    for act in sorted({r["action"] for r in allrows}):
        b = summarise([r for r in allrows if r["action"] == act], a.near)
        by_action[f"a{act} {ACTIONS.get(act)}"] = {"right_elbow_top1_near": b["right_elbow"]["top1_near_rate"] if b["right_elbow"] else None,
                                                   "left_elbow_top1_near": b["left_elbow"]["top1_near_rate"] if b["left_elbow"] else None}
    meta = {"reference": "MediaPipe Pose Landmarker conf>=0.5 (NOT ground truth)", "near_torso": a.near, "ckpt": a.ckpt,
            "mediapipe": "re-run " + Path(a.mp_model).name if a.mp_model else "as recorded by the live engine", "mirrored_input": a.mirror,
            "kind": a.kind, "device": a.device, "videos": len(per),
            "note": "distances in torso lengths per video; top-K = 16 highest-probability sites of the same forward pass"}
    with open(out / "lr_diagnose.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summ, "by_action": by_action, "videos": per}, f, indent=1)
    sheet(err_items, out / "review_error_frames.jpg", "Pulled-to-other-side frames (one per video)")
    sheet(contact_items, out / "review_contact_frames.jpg", "True contact frames (clap / arm cross): must NOT be treated as errors")
    print(json.dumps(summ["all"], indent=1))
    for j in ("left_elbow", "right_elbow", "left_wrist", "right_wrist"):
        print(j, json.dumps(summ[j]))
    print("saved", out)


if __name__ == "__main__":
    main()
