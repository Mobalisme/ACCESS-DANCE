"""P-V03b: DTW also raises the similarity of DIFFERENT movements (P-V03: 0.41 -> 0.51).  Which reading
separates same from different movements best, and does it keep the speed-difference gain?
Same 400 + 400 real UTD pairs as P-V03 (same seed).  Scores compared (all on one DTW per band):
  corr          old constant-shift correlation (pair_sync)
  sim@band      DTW aligned similarity with alignment band 0.25 / 0.5 / 1.0 / 1.5 s
  -cost@1.5     negative mean DTW path cost (distance after alignment, SCALE units)
  sim*warp@1.5  aligned similarity x exp(-warp), warp = mean |local slope - 1| of the path (how much time had
                to be bent); bending a different movement into shape costs warp
AUC same-vs-different action, and AUC for the different-speed subset (duration ratio >= 1.3) vs different.
  python -m motion_core.phase_eval_b <capture_keypoints dir> --out ...
"""
import argparse, glob, json, os, re
from itertools import combinations
import numpy as np
from .io import load_mediapipe_npz
from .post import postprocess
from .group import _angle_table, pair_sync
from .phase import prepare, dtw, aligned_similarity, span
from .phase_eval import auc, FPS
from .motion import Motion


def warp_amount(pa, pb, fps):
    k = max(2, int(0.2 * fps))
    if len(pa) <= 2 * k:
        return 0.0
    da, db = pa[k:] - pa[:-k], pb[k:] - pb[:-k]
    ok = da > 0
    slope = db[ok] / da[ok]
    g = (pb[-1] - pb[0]) / max(pa[-1] - pa[0], 1)
    return float(np.mean(np.abs(np.log(np.clip(slope, 0.1, 10)) - np.log(max(g, 1e-3)))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("keypoints_dir"); ap.add_argument("--out"); ap.add_argument("--pairs", type=int, default=400)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.keypoints_dir, "a*_s*_t*_color.npz")))
    meta = [(f, *map(int, re.findall(r"a(\d+)_s(\d+)_t(\d+)", os.path.basename(f))[0][:2])) for f in files]
    rng = np.random.default_rng(1211)
    same = [(x, y) for x, y in combinations(meta, 2) if x[1] == y[1] and x[2] != y[2]]
    diff = [(x, y) for x, y in combinations(meta, 2) if x[1] != y[1]]
    rng.shuffle(same); rng.shuffle(diff)
    cache = {}
    def tab(f):
        if f not in cache:
            p = postprocess(load_mediapipe_npz(f))
            pt = Motion(**{**p.__dict__, "t": p.t - p.t[0]})
            cache[f] = (_angle_table(pt, np.arange(0, 8.0, 1 / FPS)), p.t[-1] - p.t[0])
        return cache[f]
    rows = {"same": [], "diff": []}
    for label, pairs in (("same", same[:a.pairs]), ("diff", diff[:a.pairs])):
        for x, y in pairs:
            (TA, da), (TB, db) = tab(x[0]), tab(y[0])
            rec = dict(dur_ratio=max(da, db) / max(min(da, db), 1e-6))
            s = pair_sync(TA, TB, FPS, max_lag_s=1.0, min_overlap_s=1.0)
            rec["corr"] = None if s is None else s["corr"]
            p = prepare(TA, TB)
            if p is None:
                rows[label].append(rec); continue
            Xa, Xb = p[0], p[1]
            (la, ha), (lb, hb) = span(Xa), span(Xb)
            Xa, Xb = Xa[la:ha], Xb[lb:hb]
            for band in (0.25, 0.5, 1.0, 1.5):
                r = dtw(Xa, Xb, FPS, band_s=band)
                if r is None:
                    continue
                sim = aligned_similarity(Xa, Xb, r["path_a"], r["path_b"])
                rec[f"sim@{band}"] = sim
                if band == 1.5:
                    rec["-cost@1.5"] = -r["cost"]
                    rec["sim*warp@1.5"] = sim * np.exp(-warp_amount(r["path_a"], r["path_b"], FPS))
            rows[label].append(rec)
    keys = ["corr", "sim@0.25", "sim@0.5", "sim@1.0", "sim@1.5", "-cost@1.5", "sim*warp@1.5"]
    summ = {}
    for k in keys:
        pos = [r.get(k) for r in rows["same"]]; neg = [r.get(k) for r in rows["diff"]]
        slow = [r.get(k) for r in rows["same"] if r["dur_ratio"] >= 1.3]
        summ[k] = dict(auc=auc(pos, neg), auc_slow_vs_diff=auc(slow, neg), n_slow=len(slow),
                       mean_same=round(float(np.nanmean([v for v in pos if v is not None])), 3),
                       mean_diff=round(float(np.nanmean([v for v in neg if v is not None])), 3))
        print(f"{k:13s} AUC {summ[k]['auc']}  slow-subset AUC {summ[k]['auc_slow_vs_diff']} (n {len(slow)})  "
              f"mean same {summ[k]['mean_same']} diff {summ[k]['mean_diff']}", flush=True)
    if a.out:
        json.dump(dict(summary=summ, n_same=len(rows["same"]), n_diff=len(rows["diff"])), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
