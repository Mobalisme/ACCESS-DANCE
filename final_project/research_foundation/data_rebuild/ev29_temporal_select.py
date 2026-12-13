"""E-V29: Adaptive Temporal Selection - choose each joint among HPM's EXISTING top-K candidates using the previous frames.

    python ev29_temporal_select.py work/ev26_cand/utd_FD_seed416.npz --sessions ../../data/live_sessions/rt_v01b_20261212

What it is / is not (see EXPERIMENTS E-V29):
  * It only CHOOSES among candidates the network already produced (dumped by ev26_cand_dump.py).  The network, its
    sampling positions and its candidates are unchanged.  So a result here is NOT a test of Motion Trajectory Sampling
    (which would move the network's own sampling positions); it is a test of temporal selection only.
  * Causal: frame t uses frames <= t only (live use).  No re-training, no val1000.

Score of a candidate set (per frame, distances in units of B = 102.4 crop px, as in E-V26):
  unary      log p (model evidence)
  structure  E-V26 terms (Conditional Repulsion, side attraction, limb length), optional
  temporal   - w * r_j * e_j * min((d / sigma_j)^2, cap)        (only for joints with an active track)
             d        distance to the joint's predicted position (previous position + damped velocity), mapped into
                      this frame's crop (the crop moves with the person; the transform is recovered per frame)
             sigma_j  s0 + kv * predicted step + sg * (missed frames)     (uncertainty grows with speed and gaps)
             r_j      track reliability in [0,1]: rises when the chosen joint lands near its prediction, falls otherwise
             e_j      1 - p(best candidate of j): a very confident current observation listens less to the past
             cap      beyond ~2 sigma every candidate pays the same: the past can break ties, it cannot veto evidence
Re-search (so a wrong track is not kept):
  joint      if the choice WITH time differs (> 0.25B) from the choice WITHOUT time for R frames in a row, the joint's
             track is dropped and the time-free choice is used
  arm        if 2+ joints of one arm are re-searched in the same frame, the whole arm restarts
  all        if the crop transform jumps (box moved > 1 box / scale change > 35%) or > 5 frames are missing
Variants (A..H with E-V28 filters): top1 / S (structure) / T (time only) / S+T, plus ablations: no adaptive weight,
no re-search, no velocity (position only), and K = 2, 5, 8, 16 candidates per joint.  "beam" keeps the M best whole-body
hypotheses over time (Motion Particle Field, first version) instead of one.

Evaluation (same as E-V26, plus timing): side correct vs Kinect, near MediaPipe, false collapse, true contact kept;
parameters CHOSEN on UTD subjects 1,3,5,7, REPORTED on 2,4,6,8.  UTD numbers are DEVELOPMENT evaluation (those
subjects have been looked at in E-V26/E-V28), not an independent test.
Outputs: <dump dir>/ev29/<name>.npz (pred in crop px, rows aligned with the dump; for ev28_motion_filter.py --pred) and
<dump dir>/ev29/ev29.json
"""
import argparse, itertools, json, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
import ev26_select as S  # noqa: E402

B = S.B
ARMS = ((0, 2, 4), (1, 3, 5))
STRUCT = dict(S.SETTINGS["rep0w+side+len"])


def decode_k(cc, uu, w, M=128):
    """One frame. cc (8,K,2), uu (8,K). E-V26 search, generalised to any K: each arm chain is enumerated (K^3), the M best
    chains per arm are kept, then left x right pairs are scored.  Exact when K^3 <= M (K <= 5)."""
    K = cc.shape[1]
    idx = np.array(list(itertools.product(range(K), repeat=3)))
    rep = lambda a, b: np.exp(-(np.linalg.norm(a - b, axis=-1) / (0.05 * B)) ** 2)
    out = np.empty((8, 2), np.float32)
    arms = []
    for sh, el, wr in ARMS:
        Sx, E, Wr = cc[sh][idx[:, 0]], cc[el][idx[:, 1]], cc[wr][idx[:, 2]]
        s = uu[sh][idx[:, 0]] + uu[el][idx[:, 1]] + uu[wr][idx[:, 2]]
        if w and w["len"]:
            ua, fa = np.linalg.norm(Sx - E, axis=-1), np.linalg.norm(E - Wr, axis=-1)
            s = s - w["len"] * (np.maximum(ua - 0.35 * B, 0) ** 2 + np.maximum(fa - 0.35 * B, 0) ** 2) / (0.05 * B) ** 2
        if len(s) > M:
            keep = np.argpartition(-s, M)[:M]; s, Sx, E, Wr = s[keep], Sx[keep], E[keep], Wr[keep]
        arms.append((s, Sx, E, Wr))
    (sl, Sl, El, Wl), (sr, Sr, Er, Wr_) = arms
    tot = sl[:, None] + sr[None, :]
    if w and w["rep"]:
        tot = tot - w["rep"] * (rep(Sl[:, None], Sr[None]) + rep(El[:, None], Er[None])) - w["rep_wrist"] * rep(Wl[:, None], Wr_[None])
    if w and w["side"]:
        el_own_l = np.linalg.norm(El - Sl, axis=-1); el_own_r = np.linalg.norm(Er - Sr, axis=-1)
        a = np.linalg.norm(El[:, None] - Sr[None], axis=-1); b = np.linalg.norm(Er[None] - Sl[:, None], axis=-1)
        tot = tot - w["side"] * (np.maximum(el_own_l[:, None] - a, 0) + np.maximum(el_own_r[None] - b, 0)) / B * 10
    i, j = np.unravel_index(np.argmax(tot), tot.shape)
    out[[0, 2, 4]] = [Sl[i], El[i], Wl[i]]; out[[1, 3, 5]] = [Sr[j], Er[j], Wr_[j]]
    H = uu[6][:, None] + uu[7][None]
    if w and w["rep"]:
        H = H - w["rep"] * rep(cc[6][:, None], cc[7][None])
    a, b = np.unravel_index(np.argmax(H), H.shape)
    out[6], out[7] = cc[6][a], cc[7][b]
    return out


def choose(cc, uu, struct):
    if struct:
        return decode_k(cc, uu, STRUCT)
    return np.take_along_axis(cc, uu.argmax(1)[:, None, None].repeat(2, -1), 1)[:, 0]


def transforms(dd, sessions):
    """crop px = (image px - x0) * s per dump row, recovered from MediaPipe (stored in crop px in the dump and in image
    px in the session).  Returns (N,) s, (N,2) x0, (N,) ok."""
    root = Path(sessions) / "utd"; cache = {}
    N = len(dd["video"]); s = np.full(N, np.nan); x0 = np.full((N, 2), np.nan)
    for i, (v, fi) in enumerate(zip(dd["video"], dd["frame"])):
        v = str(v)
        if v not in cache:
            sd = sorted(p.parent for p in (root / v).rglob("motion_raw.adm.npz"))
            if not sd:
                cache[v] = None; continue
            m = np.load(sd[-1] / "motion_raw.adm.npz")
            cache[v] = (m["xy"][:, 5:13].astype(float) * [640, 480], m["conf"][:, 5:13] >= 0.5)
        if cache[v] is None or fi >= len(cache[v][0]):
            continue
        A, ca = cache[v][0][fi], cache[v][1][fi]
        ok = ca & dd["mpv"][i] & np.isfinite(A).all(-1)
        if ok.sum() < 3:
            continue
        Am, Bm = A[ok], dd["mp"][i][ok]
        sc = np.sqrt(((Bm - Bm.mean(0)) ** 2).sum() / max(((Am - Am.mean(0)) ** 2).sum(), 1e-9))
        s[i] = sc; x0[i] = (Am - Bm / sc).mean(0)
    return s, x0, np.isfinite(s)


def run_temporal(dd, s, x0, ok, cfg, rows):
    """Causal temporal selection over the dump rows `rows` (all frames of the videos to process, any order)."""
    K = cfg["K"]; cand, prob = dd["cand"][:, :, :K], dd["prob"][:, :, :K]
    pred = np.full((len(dd["video"]), 8, 2), np.nan, np.float32)
    stats = {"joint_research": 0, "arm_research": 0, "full_reset": 0, "frames": 0}
    order = sorted(rows, key=lambda i: (str(dd["video"][i]), int(dd["frame"][i])))
    t0 = time.perf_counter(); last_v = None
    for i in order:
        v, fi = str(dd["video"][i]), int(dd["frame"][i])
        cc, uu = cand[i], np.log(prob[i] + 1e-6)
        if not cfg["time"]:
            pred[i] = choose(cc, uu, cfg["struct"]); stats["frames"] += 1; continue
        if v != last_v:
            st = {"pos": [None] * 8, "vel": [np.zeros(2)] * 8, "r": np.full(8, cfg["r0"]), "div": np.zeros(8, int),
                  "fi": None, "s": None, "x0": None}
            last_v = v
        reset_all = (not ok[i]) or st["fi"] is None or fi - st["fi"] > 5
        if not reset_all and st["s"] is not None:
            box_jump = np.linalg.norm(x0[i] - st["x0"]) * s[i] > B or abs(np.log(s[i] / st["s"])) > np.log(1.35)
            reset_all = box_jump
        if reset_all and st["fi"] is not None:
            stats["full_reset"] += 1
        if reset_all:
            st["pos"] = [None] * 8; st["vel"] = [np.zeros(2)] * 8; st["r"] = np.full(8, cfg["r0"]); st["div"][:] = 0
        gap = 1 if st["fi"] is None else max(1, fi - st["fi"])
        tu = np.zeros_like(uu); pc_all = [None] * 8; sig_all = np.ones(8)
        if ok[i]:
            for j in range(8):
                if st["pos"][j] is None:
                    continue
                vel = st["vel"][j] if cfg["velocity"] else np.zeros(2)
                p_img = st["pos"][j] + vel * gap * cfg["damp"]
                pc = (p_img - x0[i]) * s[i]
                step = np.linalg.norm(vel * gap) * s[i] / B
                sig = cfg["s0"] + cfg["kv"] * step + cfg["sg"] * (gap - 1)
                d = np.linalg.norm(cc[j] - pc, axis=-1) / B
                wj = cfg["w"]
                if cfg["adaptive"]:
                    wj = wj * st["r"][j] * (1.0 - float(prob[i, j].max()))
                tu[j] = -wj * np.minimum((d / sig) ** 2, cfg["cap"])
                pc_all[j] = pc; sig_all[j] = sig
        chosen = choose(cc, uu + tu, cfg["struct"])
        if cfg["research"]:
            free = choose(cc, uu, cfg["struct"])
            far = np.linalg.norm(chosen - free, axis=-1) / B > 0.25
            st["div"] = np.where(far, st["div"] + 1, 0)
            redo = st["div"] >= cfg["R"]
            for arm in ARMS:
                if redo[list(arm)].sum() >= 2:
                    redo[list(arm)] = True; stats["arm_research"] += 1
            if redo.any():
                stats["joint_research"] += int(redo.sum())
                chosen[redo] = free[redo]
                for j in np.where(redo)[0]:
                    st["pos"][j] = None; st["vel"][j] = np.zeros(2); st["r"][j] = cfg["r0"]; st["div"][j] = 0
        pred[i] = chosen; stats["frames"] += 1
        if ok[i]:
            new = chosen / s[i] + x0[i]
            for j in range(8):
                if st["pos"][j] is not None:
                    v_new = (new[j] - st["pos"][j]) / gap
                    st["vel"][j] = cfg["va"] * v_new + (1 - cfg["va"]) * st["vel"][j]
                    hit = pc_all[j] is not None and np.linalg.norm(chosen[j] - pc_all[j]) / B < 2 * sig_all[j]
                    st["r"][j] = min(1.0, 0.8 * st["r"][j] + 0.2 * (1.0 if hit else 0.0))
                st["pos"][j] = new[j]
            st["fi"], st["s"], st["x0"] = fi, s[i], x0[i]
    stats["ms_per_frame"] = round(1000 * (time.perf_counter() - t0) / max(1, stats["frames"]), 3)
    return pred, stats


def run_beam(dd, s, x0, ok, cfg, rows, M=3, L=8):
    """Motion Particle Field, first version: keep the M best whole-body hypotheses (paths) over time.  Each frame every
    hypothesis is extended by the L best structure-scored candidate sets (from the top-K), scored by
    unary + structure + temporal(hypothesis' own history); the best M survive.  Output = best hypothesis now (causal).
    The temporal term is the same non-adaptive capped term as run_temporal."""
    K = cfg["K"]; cand, prob = dd["cand"][:, :, :K], dd["prob"][:, :, :K]
    pred = np.full((len(dd["video"]), 8, 2), np.nan, np.float32)
    order = sorted(rows, key=lambda i: (str(dd["video"][i]), int(dd["frame"][i])))
    t0 = time.perf_counter(); n = 0; last_v = None; hyps = []
    for i in order:
        v, fi = str(dd["video"][i]), int(dd["frame"][i])
        cc, uu = cand[i], np.log(prob[i] + 1e-6)
        if v != last_v or not ok[i] or (hyps and fi - hyps[0]["fi"] > 5):
            hyps = []; last_v = v
        # L diverse candidate sets: the best set, plus sets forced to each of the next-best choices per arm/joint
        sets = [decode_k(cc, uu, STRUCT)]
        for j in range(8):
            for k in range(1, min(K, 3)):
                u2 = uu.copy(); u2[j] = -1e3; u2[j, k] = uu[j, 0] + 5
                sets.append(decode_k(cc, u2, STRUCT))
        sets = np.unique(np.round(np.stack(sets), 2), axis=0)[: max(L, 1) * 4]
        # unary+structure score of each set: log p of the candidate each joint uses
        def set_score(P):
            idx = np.linalg.norm(cc - P[:, None], axis=-1).argmin(1)
            return float(uu[np.arange(8), idx].sum())
        base = np.array([set_score(P) for P in sets])
        top = np.argsort(-base)[:L]
        new_h = []
        if not hyps:
            for t in top:
                img = sets[t] / s[i] + x0[i]
                new_h.append({"score": base[t], "img": img, "vel": np.zeros((8, 2)), "fi": fi, "P": sets[t]})
        else:
            for h in hyps:
                gap = max(1, fi - h["fi"])
                p_img = h["img"] + h["vel"] * gap * cfg["damp"]
                pc = (p_img - x0[i]) * s[i]
                sig = cfg["s0"] + cfg["kv"] * np.linalg.norm(h["vel"] * gap, axis=-1) * s[i] / B
                for t in top:
                    d = np.linalg.norm(sets[t] - pc, axis=-1) / B
                    tt = -cfg["w"] * np.minimum((d / sig) ** 2, cfg["cap"]).sum()
                    img = sets[t] / s[i] + x0[i]
                    vel = cfg["va"] * (img - h["img"]) / gap + (1 - cfg["va"]) * h["vel"]
                    new_h.append({"score": 0.7 * h["score"] + base[t] + tt, "img": img, "vel": vel, "fi": fi, "P": sets[t]})
        new_h.sort(key=lambda h: -h["score"])
        hyps = new_h[:M]
        pred[i] = hyps[0]["P"]; n += 1
    return pred, {"frames": n, "ms_per_frame": round(1000 * (time.perf_counter() - t0) / max(1, n), 3), "M": M, "L": L}


BASE = dict(K=5, struct=True, time=True, adaptive=True, research=True, velocity=True,
            w=1.0, s0=0.05, kv=0.5, sg=0.03, cap=4.0, damp=0.7, va=0.5, r0=0.5, R=2)


def variants(best):
    b = dict(BASE, **best)
    return {
        "A_top1": dict(b, struct=False, time=False, K=1),
        "B_struct": dict(b, time=False),
        "T_time": dict(b, struct=False),
        "ST_full": dict(b),
        "ST_no_adaptive": dict(b, adaptive=False),
        "ST_no_research": dict(b, research=False),
        "ST_no_velocity": dict(b, velocity=False),
        "ST_K2": dict(b, K=2), "ST_K8": dict(b, K=8), "ST_K16": dict(b, K=16),
        "B_struct_K2": dict(b, time=False, K=2), "B_struct_K8": dict(b, time=False, K=8), "B_struct_K16": dict(b, time=False, K=16),
        "ST_beam3": dict(b, beam=3),
    }


def evaluate(pred, dd, mask):
    r = S.eval_utd(pred, dd, mask)
    # the E-V26 pair metrics use MediaPipe as reference; MediaPipe itself can merge crossed wrists (seen in a6 'arm
    # cross': MediaPipe wrists 0.04B apart while Kinect has them 0.2B apart).  So the same metrics are also computed
    # with Kinect as reference.  Neither is ground truth.
    k = dd["kin"][mask]; kv = np.isfinite(k).all(-1)
    rk = S.pair_stats(pred[mask], np.nan_to_num(k), kv)
    r.update({"false_collapse_kinect": rk["false_collapse"], "true_contact_kept_kinect": rk["true_contact_kept"],
              "n_contact_kinect": rk["n_contact"]})
    return {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump"); ap.add_argument("--sessions", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="run only these variants")
    ap.add_argument("--no-grid", action="store_true", help="skip the parameter grid (use BASE)")
    ap.add_argument("--export-tf", action="store_true", help="only write ev29/utd_tf.npz (crop<->image transform per dump row: "
                    "s, x0, ok, video, frame; numbers only, no images) and stop.  With the dump this is all later selection/filter "
                    "experiments need, so they can be iterated without the session folders.")
    a = ap.parse_args()
    dd = dict(np.load(a.dump, allow_pickle=False))
    out_dir = Path(a.dump).parent / "ev29"; out_dir.mkdir(exist_ok=True)
    tag = Path(a.dump).stem
    s, x0, ok = transforms(dd, a.sessions)
    if a.export_tf:
        f = out_dir / "utd_tf.npz"
        np.savez_compressed(f, s=s.astype(np.float32), x0=x0.astype(np.float32), ok=ok, video=dd["video"], frame=dd["frame"])
        print("written", f, "rows", len(s), "ok", round(float(ok.mean()), 4)); return
    subj = np.array([int(str(v).split("_s")[1].split("_")[0]) for v in dd["video"]])
    sel, rep = subj % 2 == 1, subj % 2 == 0
    print(f"{tag}: rows {len(s)}, transform ok {ok.mean():.3f}, select rows {sel.sum()}, report rows {rep.sum()}", flush=True)

    # parameter choice on SELECT subjects only: highest Kinect side-correct among settings whose near-MediaPipe share
    # does not fall more than 1 point below structure-only selection (time must not pull joints off the person)
    ref = evaluate(run_temporal(dd, s, x0, ok, dict(BASE, time=False), np.where(sel)[0])[0], dd, sel)
    best, grid_log = {}, []
    if not a.no_grid:
        best_v = -1
        for w_, s0, R in itertools.product((0.5, 1.0, 2.0, 4.0), (0.05, 0.1), (2, 3)):
            cfg = dict(BASE, w=w_, s0=s0, R=R)
            r = evaluate(run_temporal(dd, s, x0, ok, cfg, np.where(sel)[0])[0], dd, sel)
            grid_log.append({"w": w_, "s0": s0, "R": R, **r})
            okc = r["near_mp"] >= ref["near_mp"] - 0.01
            if okc and r["side_ok_kinect"] > best_v:
                best_v, best = r["side_ok_kinect"], {"w": w_, "s0": s0, "R": R}
        print("chosen on select subjects:", best, "| structure-only select side", ref["side_ok_kinect"], "near", ref["near_mp"], flush=True)

    res = {}
    for name, cfg in variants(best).items():
        if a.only and name not in a.only:
            continue
        allrows = np.arange(len(s))
        if cfg.get("beam"):
            pred, st = run_beam(dd, s, x0, ok, cfg, allrows, M=cfg["beam"])
        else:
            pred, st = run_temporal(dd, s, x0, ok, cfg, allrows)
        res[name] = {"cfg": {k: v for k, v in cfg.items()}, "stats": st,
                     "select_s1357": evaluate(pred, dd, sel), "report_s2468": evaluate(pred, dd, rep)}
        np.savez_compressed(out_dir / f"{tag}__{name}.npz", pred=pred)
        R_ = res[name]["report_s2468"]
        print(f"{name:16s} report: side {R_['side_ok_kinect']:.4f} near_mp {R_['near_mp']:.4f} collapse mp/kin {R_['false_collapse']:.3f}/"
              f"{R_['false_collapse_kinect']:.3f} contact mp/kin {R_['true_contact_kept']}/{R_['true_contact_kept_kinect']}"
              f" (n {R_['n_contact']}/{R_['n_contact_kinect']}) | {st['ms_per_frame']} ms/frame", flush=True)
    meta = {"experiment": "E-V29 Adaptive Temporal Selection (selection among existing candidates only)",
            "dump": str(a.dump), "chosen_params_on_select": best, "grid_on_select": grid_log,
            "note": "UTD = development evaluation; subjects 2,4,6,8 were also reported in E-V26/E-V28", "results": res}
    (out_dir / f"ev29_{tag}.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    print("written", out_dir)


if __name__ == "__main__":
    main()
