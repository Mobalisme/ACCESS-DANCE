"""E-V32 failure analysis: what the remaining wrong wrists look like after the E-V31 tracker (reads dumps + a pred file).

    python ev32_diagnose.py work/ev26_cand --pred work/ev26_cand/ev31/seed417__track_k0.0.npz --source seed417
    python ev32_diagnose.py work/ev26_cand --pred work/ev26_cand/ev32/seed417__chosen.npz   --source seed417

Prints, for each wrist (development evaluation, UTD; Kinect decides 'wrong side', MediaPipe is used only to describe
WHERE the wrong prediction is):
  1. left/right-correct by distance between the two Kinect wrists (close pairs are harder and partly a metric effect)
  2. where the wrong predictions are: within 0.1 B of MediaPipe's own wrist (metric / joint-definition flips),
     on the OTHER wrist (M1, duplicate), or elsewhere (M2) with the nearest MediaPipe joint
  3. whether a candidate mode on the correct side existed in the own channel (yes -> a selection error, no -> the
     network gave nothing to select)
  4. arm length of the wrong predictions against this video's Kinect arm (why online limb calibration helps)
First run 2026-12-12 on the E-V31 output: most wrong left wrists were selection errors (own-side mode present in
86-90 %); 3 seeds pooled, report subjects: 438 wrong left wrists = 25 metric flips + 145 on the other wrist + 268
elsewhere, and 'elsewhere' was mostly the own hip (the arm is raised but the wrist stays at the resting place).
"""
import argparse, collections, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm"))
import ev26_select as S       # noqa: E402
import hpm_select as HS       # noqa: E402

B = S.B; OTH = S.OTH
NAMES = ["lsh", "rsh", "lel", "rel", "lwr", "rwr", "lhip", "rhip"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps"); ap.add_argument("--pred", required=True); ap.add_argument("--source", default="seed417", help="seedNNN or 3seeds (for the candidate modes)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[416, 417, 418])
    a = ap.parse_args()
    dumps = Path(a.dumps)
    use = a.seeds if a.source.endswith("seeds") else [int(a.source.replace("seed", ""))]
    import ev31_track_select as E31
    U = E31.load_utd(dumps, use)
    d0 = next(iter(U.values())); vid = d0["video"].astype(str); k = d0["kin"]; kv = np.isfinite(k).all(-1); mp = d0["mp"]; mv = d0["mpv"]
    subj = np.array([int(v.split("_s")[1].split("_")[0]) for v in vid]); act = np.array([int(v.split("_")[0][1:]) for v in vid])
    mc, mm = E31.modes_of([U[s]["cand"] for s in U], [U[s]["prob"] for s in U], d0.get("unit"))
    pred = np.load(a.pred)["pred"]
    for part, m0 in (("select subjects 1,3,5,7", subj % 2 == 1), ("report subjects 2,4,6,8", subj % 2 == 0)):
        print(f"== {part}")
        for j in (4, 5):
            kd = np.linalg.norm(k[:, j] - k[:, OTH[j]], axis=-1) / B; v = m0 & kv[:, j] & kv[:, OTH[j]]
            ok = np.linalg.norm(pred[:, j] - k[:, j], axis=-1) < np.linalg.norm(pred[:, j] - k[:, OTH[j]], axis=-1)
            okm = np.linalg.norm(mp[:, j] - k[:, j], axis=-1) < np.linalg.norm(mp[:, j] - k[:, OTH[j]], axis=-1)
            bins = " | ".join(f"{lo}-{hi if hi < 9 else ''}B n {int((v & (kd > lo) & (kd <= hi)).sum())}: {ok[v & (kd > lo) & (kd <= hi)].mean():.3f} (MediaPipe {okm[v & (kd > lo) & (kd <= hi) & mv[:, j]].mean():.3f})"
                              for lo, hi in ((0.12, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 9)))
            print(f" {NAMES[j]} 1. side by Kinect pair distance: {bins}")
            sep = v & (kd > 0.12) & mv.all(1); bad = sep & ~ok
            dm = np.linalg.norm(pred[:, j][:, None] - mp, axis=-1) / B
            flips = bad & (dm[:, j] <= 0.1); other = bad & (dm[:, OTH[j]] <= 0.1) & (dm[:, j] > 0.1); els = bad & (dm[:, j] > 0.1) & (dm[:, OTH[j]] > 0.1)
            nn = collections.Counter(NAMES[i] for i in dm[els].argmin(1))
            print(f"     2. wrong {int(bad.sum())} of {int(sep.sum())}: near MediaPipe's own wrist {int(flips.sum())} | on the other wrist (M1) {int(other.sum())} | elsewhere (M2) {int(els.sum())}, nearest joint {dict(nn.most_common(4))}")
            do = np.linalg.norm(mc[:, j] - k[:, j][:, None], axis=-1); dx = np.linalg.norm(mc[:, j] - k[:, OTH[j]][:, None], axis=-1)
            has = ((do < dx) & (mm[:, j] > 0)).any(1)
            print(f"     3. own-side candidate mode existed in {has[bad].mean() if bad.any() else float('nan'):.2f} of the wrong frames (M1 {has[other].mean() if other.any() else float('nan'):.2f}, M2 {has[els].mean() if els.any() else float('nan'):.2f})")
            el = j - 2; fl = np.linalg.norm(pred[:, el] - pred[:, j], axis=-1); kf = np.linalg.norm(k[:, el] - k[:, j], axis=-1)
            q95 = np.zeros(len(vid))
            for x in np.unique(vid[m0]):
                r = vid == x; q95[r] = np.nanpercentile(kf[r], 95)
            good = sep & ok
            print(f"     4. forearm longer than 1.15 x this video's Kinect forearm: wrong frames {np.mean(fl[bad] > 1.15 * q95[bad]) if bad.any() else float('nan'):.2f}, correct frames {np.mean(fl[good] > 1.15 * q95[good]):.3f}")
            print("        wrong frames by action:", ", ".join(f"a{x}:{n}" for x, n in collections.Counter(act[bad]).most_common(8)))


if __name__ == "__main__":
    main()
