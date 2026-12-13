"""E-V30 / E-V31: candidate mode fusion + contact-aware multi-hypothesis selection (uses research_foundation/hpm/hpm_select.py).

    python ev31_track_select.py work/ev26_cand --sessions ../../data/live_sessions/rt_v01b_20261212
    python ev31_track_select.py work/ev26_cand --pseudo-tf            # no session files needed (see below)

No new inference and no training: reads the candidate dumps of ev26_cand_dump.py (dev_FD_seed*.npz, utd_FD_seed*.npz).

Part 1 (dev = COCO val dev + UIW dev, ground truth, single frames): top-1 site / E-V26 structure on sites / top mode /
        structure on modes, for each seed and for pooled passes (3 seeds, 3 seeds + mirrored pass).
Part 2 (UTD 216 videos, Kinect + MediaPipe references, DEVELOPMENT evaluation - these subjects were already looked at in
        E-V26/E-V28/E-V29): per-frame structure on modes (baseline) and the tracker for kappa in {0, 0.1, 0.2, 0.3, 0.5}.
        kappa is CHOSEN on subjects 1,3,5,7: highest left/right-correct among values whose contact-kept (MediaPipe ref AND
        Kinect ref) is not below the per-frame baseline of the same candidate source; REPORTED on subjects 2,4,6,8.
Metrics (all from ev26_select.py unless noted):
  side         joint closer to its own Kinect side than to the other side (frames where the Kinect pair is > 0.12B apart)
  collapse     reference pair > 0.12B apart but predicted pair < 0.05B      (shoulders, elbows, wrists, hips pooled)
  contact      reference wrists < 0.05B apart -> predicted wrists < 0.10B   (strict, the E-V26 definition)
  contact15    same with predicted wrists < 0.15B, and the median predicted wrist distance in those frames (added here: shows
               whether 'not kept' means hands slightly apart or far apart; the strict number stays the headline)
The crop moves with the person, so temporal terms need a common frame.  --sessions recovers the true crop transform from
the RT-V01b session files; --pseudo-tf assumes the MediaPipe torso keeps its centre and length within a video (checked
2026-12-12: reproduces the E-V29 numbers of the true transform to 4 decimals on UTD) and needs only the dumps.
Outputs: <dumps>/ev31/ev31.json, <dumps>/ev31/<source>__<variant>.npz (pred, crop px, rows aligned with the dump - can be
passed to ev28_motion_filter.py --pred).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm"))
import ev26_select as S       # noqa: E402
import hpm_select as HS       # noqa: E402

B = S.B; OTH = S.OTH
KAPPAS = (0.0, 0.1, 0.2, 0.3, 0.5)


def rescale(x, u):
    """Positions in the pixels of a zoomed crop (dump made with --box upper, zoom `u` per row) -> the pixels a whole-body
    crop of the same frame would have (same centre).  All numbers of these experiments are in B = whole-body box side."""
    return ((x - 64.0) / np.asarray(u, np.float64).reshape((-1,) + (1,) * (x.ndim - 1)) + 64.0).astype(np.float32)


def load_utd(dumps, seeds):
    """utd_FD_seed*.npz as dicts.  If the dump has `unit` (E-V33, --box upper): cand / fcand / mp / kin are returned in
    whole-body-crop units (so blobs are merged with a body-relative radius, as live.py does)."""
    U = {}
    for s in seeds:
        f = Path(dumps) / f"utd_FD_seed{s}.npz"
        if not f.is_file():
            continue
        d = dict(np.load(f, allow_pickle=False))
        if "unit" in d and not np.allclose(d["unit"], 1.0):
            for k_ in ("cand", "fcand", "mp", "kin"):
                d[k_] = rescale(d[k_], d["unit"])
        else:
            d.pop("unit", None)
        U[s] = d
    return U


def modes_of(cs, ps, unit=None):
    """Pool passes and merge blobs (candidates of zoomed dumps were already brought to whole-body-crop units by load_utd)."""
    c, p = HS.pool(cs, ps)
    return HS.modes(c, p)


def pseudo_tf(dd):
    mp, mv = dd["mp"].astype(np.float64), dd["mpv"]
    N = len(mp); s = np.full(N, np.nan); x0 = np.full((N, 2), np.nan)
    tor = np.linalg.norm((mp[:, 0] + mp[:, 1]) / 2 - (mp[:, 6] + mp[:, 7]) / 2, axis=-1)
    ctr = mp[:, [0, 1, 6, 7]].mean(1); ok = mv[:, [0, 1, 6, 7]].all(1) & (tor > 1)
    vid = dd["video"].astype(str)
    for v in np.unique(vid):
        m = (vid == v) & ok
        if m.any():
            T0 = np.median(tor[m]); s[m] = tor[m] / T0; x0[m] = -ctr[m] / s[m][:, None]
    return s, x0, np.isfinite(s)


def side_stats(pred, k, mask):
    kv = np.isfinite(k).all(-1); per, allv = [], []
    for j in range(8):
        sep = mask & kv[:, j] & kv[:, OTH[j]] & (np.linalg.norm(k[:, j] - k[:, OTH[j]], axis=-1) > 0.12 * B)
        ok = (np.linalg.norm(pred[:, j] - k[:, j], axis=-1) < np.linalg.norm(pred[:, j] - k[:, OTH[j]], axis=-1))[sep]
        per.append(round(float(ok.mean()), 4) if ok.size else None); allv.append(ok)
    return round(float(np.concatenate(allv).mean()), 4), per


def contact15(pred, ref, valid, mask):
    v = mask & valid[:, 4] & valid[:, 5]
    rd = np.linalg.norm(ref[:, 4] - ref[:, 5], axis=-1); pd = np.linalg.norm(pred[:, 4] - pred[:, 5], axis=-1) / B
    m = v & (rd < 0.05 * B)
    if not m.any():
        return None, None, 0
    return round(float((pd[m] < 0.15).mean()), 4), round(float(np.median(pd[m])), 4), int(m.sum())


def eval_utd(pred, dd, mask):
    k, mp, mv = dd["kin"], dd["mp"], dd["mpv"]; kv = np.isfinite(k).all(-1)
    side, per = side_stats(pred, k, mask)
    ps = S.pair_stats(pred[mask], mp[mask], mv[mask]); pk = S.pair_stats(pred[mask], np.nan_to_num(k[mask]), kv[mask])
    c15m, medm, nm = contact15(pred, mp, mv, mask); c15k, medk, nk = contact15(pred, np.nan_to_num(k), kv, mask)
    return {"side": side, "side_per_joint": per, "near_mp": round(float((np.linalg.norm(pred - mp, axis=-1) <= 0.06 * B)[mask[:, None] & mv].mean()), 4),
            "collapse_mp": round(ps["false_collapse"], 4), "collapse_kin": round(pk["false_collapse"], 4),
            "contact_mp": round(ps["true_contact_kept"], 4), "contact_kin": round(pk["true_contact_kept"], 4), "n_contact": [ps["n_contact"], pk["n_contact"]],
            "contact15_mp": c15m, "contact15_kin": c15k, "contact_median_dist_mp": medm, "contact_median_dist_kin": medk}


def eval_dev(pred, gt):
    v = np.isfinite(gt).all(-1); e = np.linalg.norm(pred - np.nan_to_num(gt), axis=-1) / B
    eo = np.linalg.norm(pred - np.nan_to_num(gt[:, OTH]), axis=-1) / B; vo = v & v[:, OTH]
    ps = S.pair_stats(pred, np.nan_to_num(gt), v)
    return {"pck005": round(float((e <= .05)[v].mean()), 4), "pck01": round(float((e <= .1)[v].mean()), 4), "pck02": round(float((e <= .2)[v].mean()), 4),
            "lr_swap": round(float(((eo <= .1) & (e > .1))[vo].mean()), 4), "false_collapse": round(ps["false_collapse"], 4),
            "true_contact_kept": ps["true_contact_kept"], "n_contact": ps["n_contact"]}


def sources(D, flip_too=True):
    seeds = sorted(D)
    cr = lambda s, k_="cand": D[s][k_]
    out = [(f"seed{s}", [cr(s)], [D[s]["prob"]]) for s in seeds]
    if len(seeds) > 1:
        out.append((f"{len(seeds)}seeds", [cr(s) for s in seeds], [D[s]["prob"] for s in seeds]))
        if flip_too:
            out.append((f"{len(seeds)}seeds+flip", sum(([cr(s), cr(s, "fcand")] for s in seeds), []), sum(([D[s]["prob"], D[s]["fprob"]] for s in seeds), [])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps"); ap.add_argument("--sessions", default=None); ap.add_argument("--pseudo-tf", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[416, 417, 418])
    a = ap.parse_args()
    dumps = Path(a.dumps); out_dir = dumps / "ev31"; out_dir.mkdir(exist_ok=True)
    res = {"experiment": "E-V30 mode fusion + E-V31 contact-aware multi-hypothesis selection", "struct": HS.STRUCT, "track": HS.TRACK,
           "note": "UTD = development evaluation (subjects reused from E-V26/28/29); dev = 305 images, +-3 points", "dev": {}, "utd": {}}

    # ---- Part 1: dev (ground truth, single frames)
    Dv = {s: dict(np.load(dumps / f"dev_FD_seed{s}.npz", allow_pickle=False)) for s in a.seeds if (dumps / f"dev_FD_seed{s}.npz").is_file()}
    if Dv:
        gt = next(iter(Dv.values()))["gt"]
        for s, d in Dv.items():
            res["dev"][f"seed{s}: top-1 site"] = eval_dev(d["cand"][:, :, 0], gt)
            res["dev"][f"seed{s}: E-V26 structure on sites"] = eval_dev(S.run(d, "rep0w+side+len"), gt)
        for name, cs, ps in sources(Dv):
            c, p = HS.pool(cs, ps); mc, mm = HS.modes(c, p)
            res["dev"][f"{name}: top mode"] = eval_dev(mc[:, :, 0], gt)
            res["dev"][f"{name}: structure on modes"] = eval_dev(HS.decode_modes(mc, mm), gt)
            res["dev"][f"{name}: structure on modes + wrist pair 2"] = eval_dev(HS.decode_modes(mc, mm, dict(HS.STRUCT, pair=dict(sh=2, el=2, hip=2, wr=2))), gt)
        print("== dev (COCO val dev + UIW dev, n = %d images)" % len(gt))
        for k_, r in res["dev"].items():
            print(f"  {k_:46s} PCK@.05 {r['pck005']:.3f}  @.1 {r['pck01']:.3f}  swap {r['lr_swap']:.3f}  collapse {r['false_collapse']:.3f}", flush=True)

    # ---- Part 2: UTD
    U = load_utd(dumps, a.seeds)
    d0 = next(iter(U.values())); unit = d0.get("unit")
    if unit is not None:
        res["box"] = "upper (E-V33): median zoom %.2f" % float(np.median(unit)); print("== zoomed dumps: median zoom", round(float(np.median(unit)), 2))
    vid = d0["video"].astype(str); fr = d0["frame"].astype(int)
    if a.sessions and not a.pseudo_tf:
        import ev29_temporal_select as E29
        s, x0, ok = E29.transforms(d0, a.sessions); res["transform"] = "true (session files)"
    else:
        s, x0, ok = pseudo_tf(d0); res["transform"] = "pseudo (MediaPipe torso anchored)"
    if not ok.all():                              # rows without a transform: tracker restarts there (kept simple: neutral transform)
        s = np.where(ok, s, 1.0); x0 = np.where(ok[:, None], x0, 0.0)
    subj = np.array([int(v.split("_s")[1].split("_")[0]) for v in vid]); sel, rep = subj % 2 == 1, subj % 2 == 0
    print(f"== UTD rows {len(s)}, transform {res['transform']} ok {ok.mean():.3f}, select {sel.sum()} report {rep.sum()}", flush=True)
    for sd, d in U.items():
        res["utd"].setdefault(f"seed{sd}", {})["top-1 site"] = {"select": eval_utd(d["cand"][:, :, 0], d0, sel), "report": eval_utd(d["cand"][:, :, 0], d0, rep)}
        p26 = S.run(d, "rep0w+side+len")
        res["utd"][f"seed{sd}"]["E-V26 structure on sites"] = {"select": eval_utd(p26, d0, sel), "report": eval_utd(p26, d0, rep)}
    for name, cs, ps in sources(U):
        mc, mm = modes_of(cs, ps, unit); R = res["utd"].setdefault(name, {})
        base = HS.decode_modes(mc, mm); R["structure on modes (per frame)"] = {"select": eval_utd(base, d0, sel), "report": eval_utd(base, d0, rep)}
        bs = R["structure on modes (per frame)"]["select"]; best = None
        for kp in KAPPAS:
            t = time.time(); pred, info = HS.select_track(mc, mm, s, x0, vid, fr, kappa=kp); ms = 1000 * (time.time() - t) / len(s)
            r = {"select": eval_utd(pred, d0, sel), "report": eval_utd(pred, d0, rep), "ms_per_frame": round(ms, 3),
                 "state_share": {"apart": round(float((info["state"] == 0).mean()), 3), "legit": round(float((info["state"] == 1).mean()), 3), "dup": round(float((info["state"] == 2).mean()), 3)}}
            R[f"tracker kappa {kp}"] = r
            np.savez_compressed(out_dir / f"{name}__track_k{kp}.npz", pred=pred)
            okc = r["select"]["contact_mp"] >= bs["contact_mp"] and r["select"]["contact_kin"] >= bs["contact_kin"]
            if okc and (best is None or r["select"]["side"] > R[f"tracker kappa {best}"]["select"]["side"]):
                best = kp
        R["kappa_chosen_on_select"] = best
        np.savez_compressed(out_dir / f"{name}__struct_modes.npz", pred=base)
        print(f"-- {name} (kappa chosen on select: {best})")
        for k_ in ["top-1 site", "E-V26 structure on sites", "structure on modes (per frame)"] + [f"tracker kappa {kp}" for kp in KAPPAS]:
            if k_ not in R: continue
            r = R[k_]["report"]
            print(f"  {k_:32s} REPORT side {r['side']:.4f} (wrists {r['side_per_joint'][4]:.3f}/{r['side_per_joint'][5]:.3f}) collapse {r['collapse_mp']:.3f}/{r['collapse_kin']:.3f}"
                  f" contact {r['contact_mp']:.3f}/{r['contact_kin']:.3f} [<0.15B {r['contact15_mp']}/{r['contact15_kin']}, median dist {r['contact_median_dist_mp']}/{r['contact_median_dist_kin']}]", flush=True)
    (out_dir / "ev31.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("written", out_dir)


if __name__ == "__main__":
    main()
