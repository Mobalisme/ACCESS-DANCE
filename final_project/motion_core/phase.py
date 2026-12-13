"""HPM-Phase (working name): time alignment of two (or more) dancers' movements.

Problem it addresses: the correlation in group.pair_sync compares the two trajectories frame by frame at one
constant lag, so the same movement done at a different SPEED scores low (UTD: 0.46).  Dynamic Time Warping
(DTW, Sakoe & Chiba 1978 - an existing method) lets the time axis stretch locally before comparing.

What is existing and what is ours (keep this honest):
  dtw(...) plain                     band-limited DTW on the angle / wrist-path channels      existing
  OnlineAligner                      causal band DTW, frontier estimate (cf. Dixon 2005 OLTW) existing idea,
                                                                                               simplified
  options, each tested ON ITS OWN against plain DTW (phase_eval.py); none is on by default:
    adaptive    channel weights from each channel's own motion energy (moving joints count more)   H1 ours
    relations   add arm-to-arm relation channels (hands distance, left-right differences)           H2 ours
                (the 'Dynamic Motion Molecule' idea: compare how joints move TOGETHER)
    confidence  each channel's cost weighted by the lower joint confidence of the two frames       H3 ours
    phase       movement-phase labels (rest / rise / accent / fall from the speed profile);
                a penalty when the two frames are in different phases                             H4 ours
    beats       music-beat constraint: penalty on local offsets far from a multiple of half a beat H6 ours
  group_align (H5): every dancer aligned to one reference dancer (the medoid) instead of all pairs.
Outputs keep the ORIGINAL timing: the offset curve says how much later/earlier B does each moment;
alignment only removes it for the 'aligned similarity', it is never thrown away.
Units: angles in degrees, wrist paths in shoulder widths x 30, so one cost scale (SCALE = 30) fits both.
"""
import numpy as np
from .group import KEYS, REL_KEYS, MIRROR, FLIP

SCALE = 30.0
OPTIONS = ("adaptive", "relations", "confidence", "phase", "beats")


def _other(B, k, mirror):
    if not mirror:
        return B.get(k), B.get("_conf_" + k)
    mk = MIRROR.get(k, k)
    if k == "arm_elev_diff" or k == "elbow_diff":
        v = B.get(k); v = None if v is None else -v
    else:
        v = B.get(mk)
        if v is not None and k in FLIP:
            v = -v
    return v, B.get("_conf_" + mk)


def prepare(A, B, mirror=False, relations=False, min_move=8.0):
    """Angle tables (group._angle_table) -> X_a, X_b (T, K), confidences (T, K), key names.
    Only channels that move (std >= min_move in A or B) are used, as in pair_sync."""
    keys = KEYS + (REL_KEYS if relations else [])
    cols, names = [], []
    for k in keys:
        a = A.get(k); b, cb = _other(B, k, mirror)
        if a is None or b is None:
            continue
        if not (np.nanstd(a) >= min_move or np.nanstd(b) >= min_move):
            continue
        ca = A.get("_conf_" + k)
        cols.append((a, b, np.ones_like(a) if ca is None else ca, np.ones_like(b) if cb is None else cb)); names.append(k)
    if not cols:
        return None
    Xa = np.stack([c[0] for c in cols], 1); Xb = np.stack([c[1] for c in cols], 1)
    Ca = np.stack([c[2] for c in cols], 1); Cb = np.stack([c[3] for c in cols], 1)
    return Xa, Xb, np.nan_to_num(Ca, nan=0.0), np.nan_to_num(Cb, nan=0.0), names


def channel_weights(Xa, Xb):
    """H1: weight of a channel = its motion energy (mean |velocity|, both dancers), normalised to mean 1."""
    e = np.nanmean(np.abs(np.diff(Xa, axis=0)), 0) + np.nanmean(np.abs(np.diff(Xb, axis=0)), 0)
    e = np.nan_to_num(e, nan=0.0)
    return e / e.mean() if e.mean() > 0 else np.ones_like(e)


def phase_labels(X, fps):
    """H4: 0 rest, 1 rising, 2 accent (local speed peak), 3 falling - from the speed of the whole vector."""
    V = np.diff(np.nan_to_num(X), axis=0, prepend=np.nan_to_num(X[:1]))
    s = np.linalg.norm(V, axis=1)
    k = max(1, int(round(0.1 * fps)))
    s = np.convolve(s, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    hi = np.percentile(s, 90) if np.any(s > 0) else 1.0
    ds = np.gradient(s)
    lab = np.where(ds >= 0, 1, 3)
    peak = np.r_[False, (s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:]), False] & (s > 0.6 * hi)
    for i in np.where(peak)[0]:
        lab[max(0, i - k):i + k + 1] = 2
    lab[s < 0.25 * hi] = 0
    return lab


def _band_cost(Xa, Xb, Ca, Cb, w, lo, hi, use_conf):
    """Cost for every cell (i, j) with lo[i] <= j < hi[i]: weighted mean over channels of the squared
    difference in SCALE units (capped at 4), over channels finite in both frames. Returns (T, Wd) + index."""
    Ta, K = Xa.shape
    Wd = int((hi - lo).max())
    jj = lo[:, None] + np.arange(Wd)[None]                       # (Ta, Wd)
    valid = jj < hi[:, None]
    jc = np.clip(jj, 0, len(Xb) - 1)
    d = (Xa[:, None, :] - Xb[jc]) / SCALE
    fin = np.isfinite(d)
    ww = np.broadcast_to(w, d.shape).copy()
    if use_conf:
        ww = ww * np.minimum(Ca[:, None, :], Cb[jc])
    ww[~fin] = 0
    c = (np.minimum(np.nan_to_num(d) ** 2, 4.0) * ww).sum(-1) / np.maximum(ww.sum(-1), 1e-9)
    c[ww.sum(-1) <= 1e-9] = 1.0                                  # nothing comparable: neutral cost
    c[~valid] = np.inf
    return c, jj


def dtw(Xa, Xb, fps, Ca=None, Cb=None, band_s=1.0, adaptive=False, confidence=False, phase=0.0,
        beats=None, beat_weight=0.5):
    """Band-limited DTW (anchored at both ends).  The band follows the line j = i * Tb / Ta, +- band_s.
    Returns dict(path_a, path_b, offset_s per A frame (B later = +), cost)."""
    Ta, Tb = len(Xa), len(Xb)
    Ca = np.ones_like(Xa) if Ca is None else Ca; Cb = np.ones_like(Xb) if Cb is None else Cb
    w = channel_weights(Xa, Xb) if adaptive else np.ones(Xa.shape[1])
    L = int(round(band_s * fps)) + 1
    centre = np.round(np.arange(Ta) * (Tb - 1) / max(Ta - 1, 1)).astype(int)
    lo = np.clip(centre - L, 0, Tb - 1); hi = np.clip(centre + L + 1, 1, Tb)
    c, jj = _band_cost(Xa, Xb, Ca, Cb, w, lo, hi, confidence)
    jc = np.clip(jj, 0, Tb - 1)
    if phase:
        pa, pb = phase_labels(Xa, fps), phase_labels(Xb, fps)
        c = c + phase * (pa[:, None] != pb[jc])
    if beats:
        period = beats * fps / 2                                  # half a beat in frames
        off = (jc - np.arange(Ta)[:, None]) / period
        c = c + beat_weight * np.abs(off - np.round(off)) * 2     # 0 on a half-beat multiple, 1 half-way
    Wd = c.shape[1]
    D = np.full((Ta, Wd), np.inf)
    # row 0
    r0 = np.where(np.isfinite(c[0]), c[0], np.inf)
    D[0] = np.cumsum(r0) if lo[0] == 0 else np.inf
    D[0, ~np.isfinite(r0)] = np.inf
    for i in range(1, Ta):
        # previous row's value at the same column j and at j-1, shifted into this row's band coordinates
        sh = lo[i] - lo[i - 1]
        idx = np.arange(Wd) + sh
        up = np.where((idx >= 0) & (idx < Wd), D[i - 1, np.clip(idx, 0, Wd - 1)], np.inf)
        dg = np.where((idx - 1 >= 0) & (idx - 1 < Wd), D[i - 1, np.clip(idx - 1, 0, Wd - 1)], np.inf)
        m = np.minimum(up, dg)
        ci = c[i]
        # D[j] = c[j] + min(m[j], D[j-1])  ->  running form with prefix sums
        S = np.cumsum(np.where(np.isfinite(ci), ci, 0.0))
        Sm1 = np.r_[0.0, S[:-1]]
        best = np.minimum.accumulate(m - Sm1)
        D[i] = np.where(np.isfinite(ci), S + best, np.inf)
    jl = Tb - 1 - lo[-1]
    if not (0 <= jl < Wd) or not np.isfinite(D[-1, jl]):
        return None
    # backtrack
    i, j = Ta - 1, Tb - 1
    pa, pb = [i], [j]
    while i > 0 or j > 0:
        cand = []
        if i > 0 and j > 0 and lo[i - 1] <= j - 1 < hi[i - 1]:
            cand.append((D[i - 1, j - 1 - lo[i - 1]], i - 1, j - 1))
        if i > 0 and lo[i - 1] <= j < hi[i - 1]:
            cand.append((D[i - 1, j - lo[i - 1]], i - 1, j))
        if j > 0 and lo[i] <= j - 1 < hi[i]:
            cand.append((D[i, j - 1 - lo[i]], i, j - 1))
        if not cand:
            break
        _, i, j = min(cand, key=lambda x: x[0])
        pa.append(i); pb.append(j)
    pa, pb = np.array(pa[::-1]), np.array(pb[::-1])
    off = np.full(Ta, np.nan)
    for a_ in range(Ta):
        js = pb[pa == a_]
        if len(js):
            off[a_] = (np.median(js) - a_) / fps
    return dict(path_a=pa, path_b=pb, offset_s=off, cost=float(D[-1, jl] / len(pa)), weights=w)


def aligned_similarity(Xa, Xb, pa, pb):
    """Mean Pearson correlation per channel along the alignment path (the 'movement shape' similarity)."""
    cs = []
    for k in range(Xa.shape[1]):
        x, y = Xa[pa, k], Xb[pb, k]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 5:
            x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
            d = np.sqrt((x * x).sum() * (y * y).sum())
            if d > 0:
                cs.append((x * y).sum() / d)
    return float(np.mean(cs)) if cs else np.nan


def tempo_ratio(pa, pb):
    """Slope of B time vs A time on the middle 80 % of the path (1 = same speed, > 1 = B slower)."""
    n = len(pa)
    s = slice(int(.1 * n), max(int(.9 * n), int(.1 * n) + 2))
    if np.ptp(pa[s]) == 0:
        return np.nan
    return float(np.polyfit(pa[s], pb[s], 1)[0])


def span(X):
    """first and one-past-last frame with any finite channel"""
    ok = np.isfinite(X).any(1)
    if not ok.any():
        return 0, 0
    return int(np.argmax(ok)), int(len(ok) - np.argmax(ok[::-1]))


def align_pair(A, B, fps, mirror=False, band_s=1.0, **opt):
    """Tables -> full HPM-Phase result for one pair (or None if nothing moves)."""
    p = prepare(A, B, mirror, relations=opt.pop("relations", False))
    if p is None:
        return None
    Xa, Xb, Ca, Cb, names = p
    # trim each dancer to the frames where THAT dancer is present (a slower dancer ends later)
    (la, ha), (lb, hb) = span(Xa), span(Xb)
    if min(ha - la, hb - lb) < 2 * fps:
        return None
    Xa, Ca, Xb, Cb = Xa[la:ha], Ca[la:ha], Xb[lb:hb], Cb[lb:hb]
    r = dtw(Xa, Xb, fps, Ca, Cb, band_s=band_s, **opt)
    if r is None:
        return None
    off = r["offset_s"] + (lb - la) / fps          # back on the common clock: original timing kept
    return dict(aligned_similarity=round(aligned_similarity(Xa, Xb, r["path_a"], r["path_b"]), 3),
                timing_offset_median_s=round(float(np.nanmedian(off)), 3),
                timing_offset_p10_p90_s=[round(float(np.nanpercentile(off, 10)), 3), round(float(np.nanpercentile(off, 90)), 3)],
                tempo_ratio_b_over_a=round(tempo_ratio(r["path_a"], r["path_b"]), 3),
                dtw_cost=round(r["cost"], 4), channels=names, start_s_in_grid=round(la / fps, 3),
                offset_curve_s=[None if not np.isfinite(v) else round(float(v), 3) for v in off])


class OnlineAligner:
    """Causal (real-time) alignment of B to A with at most `max_lag_s` delay either way.
    push(a_vec, b_vec) once per frame; returns the current offset estimate (s, B later = +) or None.
    Band cells (i, j), |i - j| <= L, are filled as frames arrive (O(L) per frame); the estimate is the
    frontier cell (max(i, j) = now) with the lowest recency-weighted path cost, median-smoothed over
    `smooth_s`; while both hold still (mean |velocity| < min_speed) the last estimate is kept.
    Uses the same frame cost as dtw (SCALE units, finite channels only)."""

    def __init__(self, fps, max_lag_s=1.0, smooth_s=1.0, weights=None, min_speed=1.0, memory_s=0.5):
        self.fps, self.L = fps, int(round(max_lag_s * fps))
        self.decay = float(np.exp(-1.0 / (memory_s * fps)))
        self.min_speed = min_speed            # SCALE units per frame (deg or wrist units); below = 'holding still'
        self.w = weights
        self.A, self.B = [], []
        self.D, self.N = {}, {}
        self.hist = []
        self.k = max(1, int(round(smooth_s * fps)))

    def _c(self, i, j):
        a, b = self.A[i], self.B[j]
        d = (a - b) / SCALE
        f = np.isfinite(d)
        if not f.any():
            return 1.0
        w = np.ones_like(d) if self.w is None else self.w
        return float((np.minimum(d[f] ** 2, 4.0) * w[f]).sum() / max(w[f].sum(), 1e-9))

    def _cell(self, i, j):
        c = self._c(i, j)
        if i == 0 and j == 0:
            self.D[0, 0], self.N[0, 0] = c, 1; return
        best, n = np.inf, 1
        for p in ((i - 1, j - 1), (i - 1, j), (i, j - 1)):
            if p in self.D and self.D[p] < best:
                best, n = self.D[p], self.N[p] + 1
        if np.isfinite(best):
            # recency weighting: older steps fade (time constant `memory_s`), so the frontier reflects the
            # last moments; without it the long shared history makes every frontier cell look the same
            self.D[i, j], self.N[i, j] = self.decay * best + c, n
        elif min(i, j) == 0:                          # open begin: a path may start on the first row/column only
            self.D[i, j], self.N[i, j] = c, 1

    def push(self, a, b):
        t = len(self.A)
        self.A.append(np.asarray(a, float)); self.B.append(np.asarray(b, float))
        for j in range(max(0, t - self.L), t):
            self._cell(t, j)
        for i in range(max(0, t - self.L), t):
            self._cell(i, t)
        self._cell(t, t)
        # forget cells that can no longer be extended (keeps memory O(L^2))
        for key in [k for k in self.D if max(k) < t - 2 * self.L - 2]:
            del self.D[key], self.N[key]
        front = [(self.D[c], c) for c in self.D if max(c) == t]
        if t < self.L // 2 or not front:
            return None
        # while both dancers hold still every lag fits equally well: keep the last estimate instead
        k = max(2, self.k // 2)
        if t >= k:
            with np.errstate(all="ignore"):
                va = np.abs(np.diff(np.stack(self.A[-k:]), axis=0)); vb = np.abs(np.diff(np.stack(self.B[-k:]), axis=0))
                sp = max(np.nanmean(va) if np.isfinite(va).any() else 0.0, np.nanmean(vb) if np.isfinite(vb).any() else 0.0)
            if not sp >= self.min_speed:
                return float(np.median(self.hist[-self.k:])) if self.hist else None
        _, (i, j) = min(front)
        self.hist.append((j - i) / self.fps)
        return float(np.median(self.hist[-self.k:]))


def group_align(tables, fps, band_s=1.0, **opt):
    """H5: align everyone to ONE reference dancer (the medoid: lowest total DTW cost to the others).
    Pairwise offsets then follow as differences, so they are consistent by construction
    (offset(a,c) = offset(a,b) + offset(b,c)).  Returns reference id and per-dancer offsets vs it."""
    ids = list(tables)
    if len(ids) < 2:
        return None
    cost = np.zeros((len(ids), len(ids)))
    res = {}
    for x in range(len(ids)):
        for y in range(len(ids)):
            if x != y:
                r = align_pair(tables[ids[x]], tables[ids[y]], fps, band_s=band_s, **dict(opt))
                res[x, y] = r
                cost[x, y] = r["dtw_cost"] if r else np.inf
    ref = int(np.argmin(np.where(np.isfinite(cost), cost, 1e9).sum(1)))
    per = {ids[y]: (0.0 if y == ref else (res[ref, y]["timing_offset_median_s"] if res[ref, y] else None)) for y in range(len(ids))}
    return dict(reference=ids[ref], offset_vs_reference_s=per)


# ------------------------------------------------------------------ solo use (Standing Solo / Seated Solo)
def compare_solo(ref, user, mirror=False, band_s=1.5, posture=None):
    """Reference choreography vs a learner (or a standing vs a seated take of the same music).
    ref / user: Motion (.adm).  Returns SEPARATE readings - never one score:
      shape_similarity_time_aligned  movement shape after DTW removed speed differences
      similarity_as_performed        same moments, no shift
      timing_offset_median_s / curve learner later (+) or earlier (-), ORIGINAL timing kept
      tempo_ratio_user_over_ref      > 1 = learner slower
      per_channel_aligned_diff       mean |difference| after alignment per channel (deg / wrist units),
                                     worst first - what to practise (e.g. right arm elevation)
    mirror=True compares the learner as in a mirror (their right = reference left).
    Seated: pass posture='seated' (channels are upper body + trunk tilt either way)."""
    from .post import postprocess
    from .group import _angle_table, pair_sync
    P = [m if m.meta.get("post") is not None else postprocess(m) for m in (ref, user)]
    fps = 30.0
    T = max(P[0].t[-1] - P[0].t[0], P[1].t[-1] - P[1].t[0])
    grid = np.arange(0, T, 1 / fps)
    from .motion import Motion
    tabs = [_angle_table(Motion(**{**p.__dict__, "t": p.t - p.t[0]}), grid) for p in P]
    al = align_pair(tabs[0], tabs[1], fps, mirror=mirror, band_s=band_s)
    if al is None:
        return None
    sync = pair_sync(tabs[0], tabs[1], fps, mirror=mirror, min_overlap_s=1.0)
    p = prepare(tabs[0], tabs[1], mirror)
    Xa, Xb = p[0], p[1]
    (la, ha), (lb, hb) = span(Xa), span(Xb)
    r = dtw(Xa[la:ha], Xb[lb:hb], fps, band_s=band_s)
    diffs = {}
    for k, name in enumerate(p[4]):
        d = np.abs(Xa[la:ha][r["path_a"], k] - Xb[lb:hb][r["path_b"], k])
        diffs[name] = round(float(np.nanmean(d)), 1)
    return dict(shape_similarity_time_aligned=al["aligned_similarity"],
                similarity_as_performed=None if sync is None else sync["corr_at_zero_lag"],
                timing_offset_median_s=al["timing_offset_median_s"], timing_offset_p10_p90_s=al["timing_offset_p10_p90_s"],
                tempo_ratio_user_over_ref=al["tempo_ratio_b_over_a"],
                per_channel_aligned_diff=dict(sorted(diffs.items(), key=lambda kv: -kv[1])),
                offset_curve_s=al["offset_curve_s"], mirror=mirror, posture=posture or ref.posture,
                note="separate readings; a timing offset is reported as measured, alignment never removes it from the record")


if __name__ == "__main__":
    import argparse, json
    from .motion import load_motion
    ap = argparse.ArgumentParser(description="HPM-Phase solo comparison: reference .adm vs learner .adm "
                                             "(or standing vs seated take of the same music)")
    ap.add_argument("ref"); ap.add_argument("user"); ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = compare_solo(load_motion(a.ref), load_motion(a.user), mirror=a.mirror)
    if res is None:
        raise SystemExit("not enough moving, overlapping data to compare")
    show = {k: v for k, v in res.items() if k != "offset_curve_s"}
    print(json.dumps(show, ensure_ascii=False, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
