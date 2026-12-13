"""E-V26/E-V27: choose each joint among HPM's top candidates with body structure, instead of top-1 alone.
No retraining: the network and its candidates are unchanged (dumped by ev26_cand_dump.py); only the choice changes.

Terms (all distances in units of B = box max side in the crop = 102.4 px):
  unary      log p of the candidate                                             (the model's own evidence)
  repulsion  w_rep * exp(-(d/0.05B)^2) between the left and right copy of the same joint     (Conditional Repulsion)
             shoulders / elbows / hips at full weight, wrists at w_rep_wrist (hands really do touch: clap)
  side       w_side * relu(d(elbow, own shoulder) - d(elbow, other shoulder)) / B            (Attraction to own chain)
  length     w_len * relu(|upper arm|, |forearm| - 0.35B)^2 / 0.05B^2                        (implausibly long limb)
  flip       E-V27: unary = log(p + q) where q = probability the MIRRORED pass gives to a site within 0.05B
Search: each arm is a chain shoulder-elbow-wrist; both arms are searched jointly over the top-K of every joint
(K=5 -> 125 x 125 combinations per frame), hips separately (K x K).  Exact for this model; ~ms per frame on CPU.

    python ev26_select.py work/ev26_cand            # evaluate every setting on every dump, write ev26_select.json

Evaluation (never val1000):
  dev  COCO val dev + UIW dev, ground truth: PCK@0.05, PCK@0.1, left-right swap, false collapse, true-contact kept
  utd  UTD 216: side correct vs Kinect (both Kinect joints > 0.12B apart), near MediaPipe (< 0.06B), false collapse
       (MediaPipe pair > 0.12B apart, output pair < 0.05B), true contact kept (MediaPipe wrists < 0.05B -> output < 0.1B)
  Settings are CHOSEN on dev + UTD subjects 1,3,5,7 and REPORTED on UTD subjects 2,4,6,8 (held out by person).
"""
import argparse, itertools, json
from pathlib import Path

import numpy as np

B = 102.4
OTH = np.array([1, 0, 3, 2, 5, 4, 7, 6])


def flip_unary(c, p, fc, fp, r=0.05 * B):
    d = np.linalg.norm(c[:, :, :, None] - fc[:, :, None], axis=-1)              # (N,8,K,Kf)
    q = np.where(d <= r, fp[:, :, None, :], 0).max(-1)
    return np.log(p + q + 1e-6)


def decode(c, u, w, K=5):
    """c (N,8,16,2) candidates, u (N,8,16) unary.  Returns (N,8,2)."""
    N = len(c)
    out = np.empty((N, 8, 2), np.float32)
    rep = lambda a, b: np.exp(-(np.linalg.norm(a - b, axis=-1) / (0.05 * B)) ** 2)
    idx = np.array(list(itertools.product(range(K), repeat=3)))                     # (125,3) sh, el, wr
    for n in range(N):
        cc, uu = c[n, :, :K], u[n, :, :K]
        arms = []
        for sh, el, wr in ((0, 2, 4), (1, 3, 5)):
            S, E, Wr = cc[sh][idx[:, 0]], cc[el][idx[:, 1]], cc[wr][idx[:, 2]]
            s = uu[sh][idx[:, 0]] + uu[el][idx[:, 1]] + uu[wr][idx[:, 2]]
            if w["len"]:
                ua, fa = np.linalg.norm(S - E, axis=-1), np.linalg.norm(E - Wr, axis=-1)
                s = s - w["len"] * (np.maximum(ua - 0.35 * B, 0) ** 2 + np.maximum(fa - 0.35 * B, 0) ** 2) / (0.05 * B) ** 2
            arms.append((s, S, E, Wr))
        (sl, Sl, El, Wl), (sr, Sr, Er, Wr_) = arms
        tot = sl[:, None] + sr[None, :]
        if w["rep"]:
            tot = tot - w["rep"] * (rep(Sl[:, None], Sr[None]) + rep(El[:, None], Er[None])) - w["rep_wrist"] * rep(Wl[:, None], Wr_[None])
        if w["side"]:
            el_own_l = np.linalg.norm(El - Sl, axis=-1); el_own_r = np.linalg.norm(Er - Sr, axis=-1)
            el_l_to_sr = np.linalg.norm(El[:, None] - Sr[None], axis=-1); el_r_to_sl = np.linalg.norm(Er[None] - Sl[:, None], axis=-1)
            tot = tot - w["side"] * (np.maximum(el_own_l[:, None] - el_l_to_sr, 0) + np.maximum(el_own_r[None] - el_r_to_sl, 0)) / B * 10
        i, j = np.unravel_index(np.argmax(tot), tot.shape)
        out[n, [0, 2, 4]] = [Sl[i], El[i], Wl[i]]; out[n, [1, 3, 5]] = [Sr[j], Er[j], Wr_[j]]
        H = uu[6][:, None] + uu[7][None]
        if w["rep"]:
            H = H - w["rep"] * rep(cc[6][:, None], cc[7][None])
        a, b = np.unravel_index(np.argmax(H), H.shape)
        out[n, 6], out[n, 7] = cc[6][a], cc[7][b]
    return out


def pair_stats(pred, ref, valid, apart=0.12 * B, close=0.05 * B):
    """false collapse: reference pair apart, prediction pair together; contact kept: reference wrists touching."""
    fc, ok = [], []
    for j in (0, 2, 4, 6):
        v = valid[:, j] & valid[:, OTH[j]]
        rd = np.linalg.norm(ref[:, j] - ref[:, OTH[j]], axis=-1); pd = np.linalg.norm(pred[:, j] - pred[:, OTH[j]], axis=-1)
        fc.append((pd < close)[v & (rd > apart)])
        if j == 4:
            ok.append((pd < 2 * close)[v & (rd < close)])
    fc = np.concatenate(fc); ok = np.concatenate(ok)
    return {"false_collapse": float(fc.mean()) if fc.size else None, "true_contact_kept": float(ok.mean()) if ok.size else None,
            "n_contact": int(ok.size)}


def eval_dev(pred, d):
    gt = d["gt"]; v = np.isfinite(gt).all(-1)
    e = np.linalg.norm(pred - np.nan_to_num(gt), axis=-1) / B
    eo = np.linalg.norm(pred - np.nan_to_num(gt[:, OTH]), axis=-1) / B
    vo = v & v[:, OTH]
    r = {"pck005": float((e <= .05)[v].mean()), "pck01": float((e <= .1)[v].mean()),
         "lr_swap": float(((eo <= .1) & (e > .1))[vo].mean()),
         "per_joint_pck01": [round(float((e[:, j] <= .1)[v[:, j]].mean()), 4) for j in range(8)]}
    r.update(pair_stats(pred, np.nan_to_num(gt), v))
    return r


def eval_utd(pred, d, mask):
    k, kv = d["kin"][mask], np.isfinite(d["kin"][mask]).all(-1)
    mp, mv = d["mp"][mask], d["mpv"][mask]
    p = pred[mask]
    side = []
    for j in range(8):
        sep = kv[:, j] & kv[:, OTH[j]] & (np.linalg.norm(k[:, j] - k[:, OTH[j]], axis=-1) > 0.12 * B)
        side.append((np.linalg.norm(p[:, j] - k[:, j], axis=-1) < np.linalg.norm(p[:, j] - k[:, OTH[j]], axis=-1))[sep])
    r = {"side_ok_kinect": float(np.concatenate(side).mean()),
         "side_ok_kinect_per_joint": [round(float(s.mean()), 3) if s.size else None for s in side],
         "near_mp": float((np.linalg.norm(p - mp, axis=-1) <= 0.06 * B)[mv].mean())}
    r.update(pair_stats(p, mp, mv))
    return r


SETTINGS = {"top1": None,
            "rep": dict(rep=2, rep_wrist=0.5, side=0, len=0),
            "rep_strong": dict(rep=4, rep_wrist=1, side=0, len=0),
            "side": dict(rep=0, rep_wrist=0, side=1, len=0),
            "rep+side": dict(rep=2, rep_wrist=0.5, side=1, len=0),
            "rep+side+len": dict(rep=2, rep_wrist=0.5, side=1, len=1),
            "flip": dict(rep=0, rep_wrist=0, side=0, len=0, flip=1),
            "flip+rep+side": dict(rep=2, rep_wrist=0.5, side=1, len=0, flip=1),
            "flip+rep+side+len": dict(rep=2, rep_wrist=0.5, side=1, len=1, flip=1),
            "rep0w+side+len": dict(rep=2, rep_wrist=0, side=1, len=1),
            "rep0w+side+len+flip": dict(rep=2, rep_wrist=0, side=1, len=1, flip=1),
            "rep4_0w+side+len": dict(rep=4, rep_wrist=0, side=1, len=1)}


def run(d, name):
    c, p = d["cand"], d["prob"]
    if name == "top1":
        return c[:, :, 0]
    w = SETTINGS[name]
    u = flip_unary(c, p, d["fcand"], d["fprob"]) if w.get("flip") else np.log(p + 1e-6)
    if not any(w[k] for k in ("rep", "side", "len")):
        return np.take_along_axis(c, u.argmax(-1)[..., None, None].repeat(2, -1), 2)[:, :, 0]
    return decode(c, u, w)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps"); ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    a = ap.parse_args()
    res = {}
    for f in sorted(Path(a.dumps).glob("*.npz")):
        d = dict(np.load(f, allow_pickle=False))
        res[f.stem] = {}
        for s in a.settings:
            pred = run(d, s)
            if f.stem.startswith("dev"):
                r = {ds: eval_dev(pred[d["dataset"] == ds], {"gt": d["gt"][d["dataset"] == ds]}) for ds in np.unique(d["dataset"])}
                r["all"] = eval_dev(pred, d)
            else:
                subj = np.array([int(v.split("_s")[1][0]) for v in d["video"]])
                r = {"select_s1357": eval_utd(pred, d, subj % 2 == 1), "report_s2468": eval_utd(pred, d, subj % 2 == 0)}
            res[f.stem][s] = r
            short = r["all"] if "all" in r else r["select_s1357"]
            print(f"{f.stem:22s} {s:20s}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in short.items() if not isinstance(v, list)}, flush=True)
    (Path(a.dumps) / "ev26_select.json").write_text(json.dumps({"settings": SETTINGS, "results": res}, indent=1))


if __name__ == "__main__":
    main()
