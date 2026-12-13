"""HPM-Phase evaluation (P-series).  Real MediaPipe keypoints of UTD-MHAD clips (single people, not dance).

P-V01  semi-synthetic, known truth: a 'dance' = 6 consecutive real UTD clips of one subject (~15-25 s).
       B = the same recording time-warped with a KNOWN warp: (a) 0.3 s delay, (b) 0.8x speed,
       (c) smooth varying speed 0.7-1.3x, (d) = (c) + plausible-but-wrong arm joints on B for 25 % of the
       time with confidence 0.55 (above the 0.5 cut, like MediaPipe guessing an occluded arm), (e) = (c)
       mirrored (B moves the other arm).  Metrics: mean |alignment error| (s) against the known warp,
       similarity by the old constant-lag correlation vs DTW aligned similarity.
P-V02  online (causal) offset tracking on (a) and (c): mean |offset error| (s) after a 1 s warm-up.
P-V03  real pairs, no warp added: same action by two DIFFERENT subjects (positives) vs different actions
       (negatives).  Score = pair_sync correlation vs DTW aligned similarity (each option alone).
       AUC for separating same from different action; and the 'different speed' subset (duration ratio
       >= 1.3) where the correlation failed before.
Each option (adaptive, relations, confidence, phase) is switched on ALONE and compared with plain DTW.
Beat constraint (H6) needs music: only the synthetic canon check in tests (no real music data here).
  python -m motion_core.phase_eval <capture_keypoints dir> [--out result.json]
"""
import argparse, glob, json, os, re, time
from itertools import combinations
import numpy as np
from .io import load_mediapipe_npz
from .post import postprocess
from .group import _angle_table, pair_sync
from .phase import prepare, dtw, aligned_similarity, align_pair, OnlineAligner, span
from .motion import Motion

FPS = 30.0
VARIANTS = {"plain": {}, "adaptive": {"adaptive": True}, "relations": {"relations": True},
            "confidence": {"confidence": True}, "phase": {"phase": 0.5}}


def table(m, grid=None):
    p = postprocess(m)
    g = np.arange(p.t[0], p.t[-1] + 1e-9, 1 / FPS) if grid is None else grid
    return _angle_table(p, g), g


def concat(ms):
    xyz, conf, t, t0 = [], [], [], 0.0
    for m in ms:
        xyz.append(m.xyz); conf.append(m.conf); t.append(m.t - m.t[0] + t0); t0 = t[-1][-1] + 1 / m.fps
    return Motion(xyz=np.concatenate(xyz), t=np.concatenate(t), conf=np.concatenate(conf), posture="standing",
                  meta={"source": "UTD concat"})


def warp(m, g, T_b, rng=None, wrong_arm=0.0, mirror=False):
    """B(tB) = A(g(tB)) for tB on a 30 fps grid of length T_b seconds.  g maps B time -> A time."""
    tb = np.arange(0, T_b, 1 / FPS)
    ta = g(tb)
    keep = (ta >= m.t[0]) & (ta <= m.t[-1])
    tb, ta = tb[keep], ta[keep]
    xyz = np.stack([np.stack([np.interp(ta, m.t, m.xyz[:, j, k]) for k in range(3)], -1) for j in range(17)], 1)
    conf = np.stack([np.interp(ta, m.t, m.conf[:, j]) for j in range(17)], 1)
    if mirror:   # B moves the other side: swap l/r joints and flip the sideways axis (before canonicalisation)
        from .skeleton import JOINTS
        sw = [JOINTS.index(n.replace("l_", "#").replace("r_", "l_").replace("#", "r_")) for n in JOINTS]
        xyz = xyz[:, sw]; conf = conf[:, sw]; xyz[..., 0] *= -1
    if wrong_arm and rng is not None:
        n = len(tb); bad = np.zeros(n, bool)
        while bad.mean() < wrong_arm:
            s = rng.integers(0, n - 20); bad[s:s + int(rng.integers(10, 30))] = True
        side = rng.choice(["l", "r"])
        from .skeleton import J
        drift = np.cumsum(rng.normal(0, 0.01, (n, 3)), 0) + rng.normal(0, 0.12, 3)
        for jn in (side + "_elbow", side + "_wrist"):
            xyz[bad, J[jn]] += drift[bad] * (2 if "wrist" in jn else 1)
            conf[bad, J[jn]] = 0.55
    return Motion(xyz=xyz, t=tb, conf=conf, posture="standing", meta={"source": "warped"}), tb, ta


def alignment_error(r, la, lb, grid, ginv):
    """r: dtw result on trimmed tables (A from frame la, B from lb); ginv maps A time -> true B time."""
    errs = []
    for ia, jb in zip(r["path_a"], r["path_b"]):
        ta = grid[ia + la]
        tb_true = ginv(ta)
        if np.isfinite(tb_true):
            errs.append(abs(grid[min(jb + lb, len(grid) - 1)] - tb_true))
    return float(np.mean(errs)) if errs else np.nan


def p_v01(files, rng, out):
    by_subject = {}
    for f in files:
        a, s, tr = map(int, re.findall(r"a(\d+)_s(\d+)_t(\d+)", os.path.basename(f))[0])
        by_subject.setdefault(s, []).append(f)
    rows = []
    speed = lambda tb: 1.0 + 0.3 * np.sin(2 * np.pi * tb / 7.0)                 # 0.7 .. 1.3 x
    for s in sorted(by_subject)[4:8]:      # subjects 5-8: the online settings were chosen on 1-3
        fs = sorted(by_subject[s], key=lambda f: rng.random())[:6]
        A = concat([load_mediapipe_npz(f) for f in fs])
        dur = A.t[-1]
        tbg = np.arange(0, dur * 1.5, 1 / 300)
        cum = np.r_[0, np.cumsum(speed(tbg[:-1]) * np.diff(tbg))]                   # A time reached at B time
        conds = {"a_delay_0.3s": (lambda tb: tb - 0.3, lambda ta: ta + 0.3, {}),
                 "b_speed_0.8x": (lambda tb: 0.8 * tb, lambda ta: ta / 0.8, {}),
                 "c_varying_0.7-1.3x": (lambda tb: np.interp(tb, tbg, cum), lambda ta: np.interp(ta, cum, tbg), {}),
                 "d_varying+wrong_arm": (lambda tb: np.interp(tb, tbg, cum), lambda ta: np.interp(ta, cum, tbg), {"wrong_arm": 0.25}),
                 "e_varying+mirrored": (lambda tb: np.interp(tb, tbg, cum), lambda ta: np.interp(ta, cum, tbg), {"mirror": True})}
        for cname, (g, ginv, kw) in conds.items():
            Bm, _, _ = warp(A, g, dur * 1.4, rng, **kw)
            # common clock: both start at 0 on one 30 fps grid
            T = max(A.t[-1], Bm.t[-1])
            grid = np.arange(0, T, 1 / FPS)
            TA, _ = table(A, grid); TB, _ = table(Bm, grid)
            sync = pair_sync(TA, TB, FPS, max_lag_s=1.0, mirror=kw.get("mirror", False))
            rec = dict(subject=s, condition=cname, seconds=round(dur, 1),
                       corr_constant_lag=None if sync is None else sync["corr"])
            for vn, opt in VARIANTS.items():
                o = dict(opt); rel = o.pop("relations", False)
                p = prepare(TA, TB, mirror=kw.get("mirror", False), relations=rel)
                Xa, Xb, Ca, Cb, _ = p
                (la, ha), (lb, hb) = span(Xa), span(Xb)
                t0 = time.perf_counter()
                r = dtw(Xa[la:ha], Xb[lb:hb], FPS, Ca[la:ha], Cb[lb:hb], band_s=2.0, **o)
                ms = (time.perf_counter() - t0) * 1000
                if r is None:
                    rec[vn] = None; continue
                rec[vn] = dict(align_err_s=round(alignment_error(r, la, lb, grid, ginv), 3),
                               aligned_similarity=round(aligned_similarity(Xa[la:ha], Xb[lb:hb], r["path_a"], r["path_b"]), 3),
                               ms=round(ms, 1))
            rows.append(rec)
            print(f"P-V01 s{s} {cname:22s} corr {rec['corr_constant_lag']} | " +
                  " ".join(f"{v}: err {rec[v]['align_err_s']} sim {rec[v]['aligned_similarity']}" for v in VARIANTS if rec.get(v)), flush=True)
            if cname in ("a_delay_0.3s", "c_varying_0.7-1.3x"):
                p = prepare(TA, TB)
                Xa, Xb = p[0], p[1]
                oa = OnlineAligner(FPS, max_lag_s=1.0)
                errs = []
                for i in range(len(grid)):
                    e = oa.push(Xa[i], Xb[i])
                    if e is not None and grid[i] > 1.0:
                        true = ginv(grid[i]) - grid[i]       # B does A's moment t later by this much
                        # online estimate is (j - i): at frontier B frame j matches A frame i -> same sign as true
                        errs.append(abs(e - true))
                out.setdefault("online", []).append(dict(subject=s, condition=cname, mean_abs_err_s=round(float(np.mean(errs)), 3),
                                                         p90_abs_err_s=round(float(np.percentile(errs, 90)), 3)))
                print(f"P-V02 s{s} {cname:22s} online offset error mean {np.mean(errs):.3f} s, p90 {np.percentile(errs, 90):.3f} s", flush=True)
    out["semi_synthetic"] = rows


def auc(pos, neg):
    pos, neg = np.asarray([p for p in pos if p is not None and np.isfinite(p)]), np.asarray([n for n in neg if n is not None and np.isfinite(n)])
    if not len(pos) or not len(neg):
        return None
    return round(float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())), 3)


def p_v03(files, rng, out, n_pairs=120):
    meta = []
    for f in files:
        a, s, tr = map(int, re.findall(r"a(\d+)_s(\d+)_t(\d+)", os.path.basename(f))[0])
        meta.append((f, a, s))
    same = [(x, y) for x, y in combinations(meta, 2) if x[1] == y[1] and x[2] != y[2]]
    diff = [(x, y) for x, y in combinations(meta, 2) if x[1] != y[1]]
    rng.shuffle(same); rng.shuffle(diff)
    cache = {}
    def tab(f):
        if f not in cache:
            m = load_mediapipe_npz(f)
            p = postprocess(m)
            g = np.arange(0, 8.0, 1 / FPS)                                   # common 8 s grid, NaN after the clip
            pt = Motion(**{**p.__dict__, "t": p.t - p.t[0]})
            cache[f] = (_angle_table(pt, g), p.t[-1] - p.t[0])
        return cache[f]
    res = {"same": [], "diff": []}
    for label, pairs in (("same", same[:n_pairs]), ("diff", diff[:n_pairs])):
        for x, y in pairs:
            (TA, da), (TB, db) = tab(x[0]), tab(y[0])
            sync = pair_sync(TA, TB, FPS, max_lag_s=1.0, min_overlap_s=1.0)
            rec = dict(a=os.path.basename(x[0]), b=os.path.basename(y[0]), dur_ratio=round(max(da, db) / max(min(da, db), 1e-6), 2),
                       corr=None if sync is None else sync["corr"])
            for vn, opt in VARIANTS.items():
                r = align_pair(TA, TB, FPS, band_s=1.5, **dict(opt))
                rec[vn] = None if r is None else r["aligned_similarity"]
                if vn == "plain" and r is not None:
                    rec["tempo_ratio"] = r["tempo_ratio_b_over_a"]
            res[label].append(rec)
    summ = {}
    for score in ["corr"] + list(VARIANTS):
        pos = [r[score] for r in res["same"]]; neg = [r[score] for r in res["diff"]]
        slow = [r[score] for r in res["same"] if r["dur_ratio"] >= 1.3]
        summ[score] = dict(auc_same_vs_diff=auc(pos, neg),
                           mean_same=round(float(np.nanmean([p for p in pos if p is not None])), 3),
                           mean_diff=round(float(np.nanmean([p for p in neg if p is not None])), 3),
                           mean_same_different_speed=round(float(np.nanmean([p for p in slow if p is not None])), 3) if slow else None,
                           n_same_different_speed=len(slow), auc_different_speed_vs_diff=auc(slow, neg))
        print(f"P-V03 {score:11s} AUC same-vs-different action {summ[score]['auc_same_vs_diff']}  mean same {summ[score]['mean_same']} "
              f"diff {summ[score]['mean_diff']}  same@different speed {summ[score]['mean_same_different_speed']} (n={len(slow)}, AUC vs diff {summ[score]['auc_different_speed_vs_diff']})", flush=True)
    # paired bootstrap (1000x, pairs resampled): AUC(option) - AUC(plain DTW), 95 % interval
    brng = np.random.default_rng(0)
    usable = lambda rs, k: [r for r in rs if r.get(k) is not None and r.get("plain") is not None]
    for k in ["corr"] + [v for v in VARIANTS if v != "plain"]:
        sp, sn = usable(res["same"], k), usable(res["diff"], k)
        ds = []
        for _ in range(1000):
            a_ = [sp[i] for i in brng.integers(0, len(sp), len(sp))]; b_ = [sn[i] for i in brng.integers(0, len(sn), len(sn))]
            ds.append(auc([r[k] for r in a_], [r[k] for r in b_]) - auc([r["plain"] for r in a_], [r["plain"] for r in b_]))
        summ[k]["auc_minus_plain_dtw"] = dict(mean=round(float(np.mean(ds)), 3), ci95=[round(float(x), 3) for x in np.percentile(ds, [2.5, 97.5])])
        print(f"P-V03 {k:11s} AUC - plain DTW AUC = {summ[k]['auc_minus_plain_dtw']}", flush=True)
    out["real_pairs"] = dict(summary=summ, n_same=len(res["same"]), n_diff=len(res["diff"]), pairs=res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keypoints_dir"); ap.add_argument("--out"); ap.add_argument("--pairs", type=int, default=400)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.keypoints_dir, "a*_s*_t*_color.npz")))
    rng = np.random.default_rng(20261211)
    out = dict(data=f"UTD-MHAD MediaPipe keypoints, {len(files)} clips (single people, actions, not dance)")
    p_v01(files, rng, out)
    p_v03(files, np.random.default_rng(1211), out, a.pairs)     # own seed: the pair sample does not depend on P-V01
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1, default=lambda o: None)


if __name__ == "__main__":
    main()
