"""HPM candidate selection: modes, structure, limb calibration, multi-hypothesis tracking (E-V30 / E-V31 / E-V32, 2026-12-12).

The network is unchanged.  It gives, per joint, its top-16 sampling sites with probabilities.  This module decides which
position each joint gets.  Units: B = 102.4 px = the person box's longer side inside the 128-px crop.

1. modes()          E-V30 'candidate mode fusion': neighbouring sites of one blob are merged into a MODE (probability-weighted
                    position, summed mass).  Candidates of several passes (seeds, mirrored pass) can be pooled first.
                    The top mode is more precise than the top site (dev PCK@0.1 +2..3 points) and far less jittery.
2. decode_modes()   structure at mode level: E-V26 terms (side attraction, limb-length cap, Conditional Repulsion for
                    shoulders / elbows / hips).  Returns the Q best whole-arm configurations per frame.
3. LimbCalibrator   E-V32 'online limb-length calibration': the limb cap is measured for this person while tracking
                    (confident frames only) instead of the loose fixed 0.35 B.
4. ArmTracker       E-V31: causal multi-hypothesis selection over time for the six arm joints with a wrist-pair state:
                      together-LEGIT  reached by continuous approach (clap, crossing)        -> no penalty, shared evidence
                      together-DUP    reached by a jump, or together when tracking starts    -> pays `lam` every frame
                    This is the contact-aware form of Conditional Repulsion: one wrist suddenly sitting on the other hand is
                    pushed back to its own evidence, while two hands that came together stay together.
5. HipSelector      max-product filter for the two hips.
6. LiveSelector     the same chain, frame by frame, for the live engine (motion_core/live.py --hpm-select track).
7. JointFilter      E-V28 choice D for the live engine: one-frame outlier gate + One-Euro filter (the unfiltered positions
                    are always kept as well).
All of it is selection among EXISTING candidates: it does not change where the network samples
(that would be Motion Trajectory Sampling, RT-V03, not implemented).

Known limits (DEVELOPMENT evaluation on UTD-MHAD, see EXPERIMENTS E-V31 / E-V32):
  * left/right correct vs Kinect 0.93 -> 0.96..0.97 (target 0.98 NOT reached); false collapse 9-10 % -> 1-2 %.
  * `kappa` (shared evidence while the wrists are legitimately together) keeps real contacts but also keeps false ones;
    `beta` (penalty, while together, for own-channel evidence somewhere else) releases a wrist whose own channel shows
    it elsewhere.  Used together with limb calibration they give the best trade found; alone, kappa glues the wrists
    after a clap and beta removes real contacts.  No setting reaches all three targets at once.
  * tried and NOT adopted (kept as options, off by default): `hold` (keep the last position without evidence),
    `ghost` (discount for a wrist at its own hip).
"""
import itertools

import numpy as np

B = 102.4
OTH = np.array([1, 0, 3, 2, 5, 4, 7, 6])
ARMS = ((0, 2, 4), (1, 3, 5))
STRUCT = dict(side=1, len=1, cap=0.35, pair=dict(sh=2, el=2, hip=2, wr=0))          # E-V26 weights, wrist term handled by the tracker
# E-V32 choice for one checkpoint (seed 417; rule in ev32_limb_calib.py, made on UTD subjects 1,3,5,7 only); development evaluation
LIVE_DEFAULT = dict(kappa=4.0, beta=10.0, limb={}, Q=32)
TRACK = dict(K=8, lam=3.0, Dn=0.18, vmax=0.1, amax=0.12, w=1.0, sigma=0.1, cap=4.0, coh=0.08, hold=False, c_miss=2.5, max_hold=5, beta=0.0)


def pool(cands, probs):
    """Pool the candidates of several passes (seeds / mirrored pass): lists of (N,8,k,2) and (N,8,k)."""
    n = len(cands)
    return np.concatenate(cands, 2), np.concatenate(probs, 2) / n


def modes(c, p, r=0.06 * B, M=4, shift=1):
    """Greedy mode finding per joint.  c (N,8,n,2), p (N,8,n) -> mc (N,8,M,2), mm (N,8,M); mass 0 = no such mode."""
    N, J, n, _ = c.shape
    mc = np.zeros((N, J, M, 2), np.float32); mm = np.zeros((N, J, M), np.float32)
    left = p.astype(np.float32).copy()
    for m in range(M):
        i = left.argmax(-1)
        ctr = np.take_along_axis(c, i[..., None, None].repeat(2, -1), 2)[:, :, 0]
        for _ in range(shift + 1):
            w = np.where(np.linalg.norm(c - ctr[:, :, None], axis=-1) <= r, left, 0)
            mass = w.sum(-1)
            ctr = np.where(mass[..., None] > 0, (w[..., None] * c).sum(2) / np.maximum(mass, 1e-9)[..., None], ctr)
        w = np.where(np.linalg.norm(c - ctr[:, :, None], axis=-1) <= r, left, 0); mass = w.sum(-1)
        mc[:, :, m] = np.where(mass[..., None] > 0, ctr, mc[:, :, 0]); mm[:, :, m] = mass
        left = np.where(w > 0, 0, left)
    return mc, mm


_IDX = {}


class LimbCalibrator:
    """E-V32 online limb-length calibration (causal, per person).

    The fixed limb cap of E-V26 (0.35 B) has to fit every body and framing, so it is loose: a wrist chosen on the other
    hand, or left behind at the hip while the arm is raised, still gives a 'possible' forearm.  This class measures THIS
    person's upper-arm and forearm length while tracking and returns a tight cap for the current frame.
      sample   = limb length between the TOP modes of an arm, divided by the torso length (shoulder centre - hip centre)
                 of the same frame; taken only when shoulder, elbow, wrist are confident (mass >= tau), the torso is
                 confident (mass >= tau_t on both shoulders and hips) and the two wrist top modes are not on one spot
      cap      = factor * quantile_q(samples so far, both arms pooled) * current torso length   (2D lengths can only be
                 SHORTER than the real limb, so only 'too long' is ever penalised)
      warm-up  = until `warm` samples exist the loose cap is returned
    Everything is measured inside one crop, so no common frame is needed and camera zoom does not matter."""

    def __init__(self, tau=0.5, tau_t=0.3, q=0.9, factor=1.15, warm=8, loose=0.35, window=600, torso_win=15):
        self.tau, self.tau_t, self.q, self.factor, self.warm, self.loose = tau, tau_t, q, factor, warm, loose
        self.window, self.torso_win = window, torso_win
        self.reset()

    def reset(self):
        self.su, self.sf, self.tor = [], [], []

    def step(self, top, tm):
        """top (8,2) crop px = top mode per joint, tm (8,) its mass.  Returns (cap_upper, cap_fore) in crop px for THIS frame
        (computed from earlier frames only), then adds this frame's samples."""
        cu = cf = self.loose * B
        if tm[[0, 1, 6, 7]].min() >= self.tau_t:
            self.tor.append(float(np.linalg.norm((top[0] + top[1]) / 2 - (top[6] + top[7]) / 2)))
            del self.tor[:-self.torso_win]
        T = float(np.median(self.tor)) if self.tor else None
        if T and T > 1e-3 and len(self.sf) >= self.warm:
            cu = self.factor * float(np.quantile(self.su, self.q)) * T; cf = self.factor * float(np.quantile(self.sf, self.q)) * T
        if T and T > 1e-3 and np.linalg.norm(top[4] - top[5]) >= 0.1 * B and tm[[0, 1, 6, 7]].min() >= self.tau_t:
            Tn = float(np.linalg.norm((top[0] + top[1]) / 2 - (top[6] + top[7]) / 2))
            if Tn > 1e-3:
                for sh, el, wr in ARMS:
                    if tm[sh] >= self.tau and tm[el] >= self.tau and tm[wr] >= self.tau:
                        self.su.append(float(np.linalg.norm(top[sh] - top[el])) / Tn); self.sf.append(float(np.linalg.norm(top[el] - top[wr])) / Tn)
                del self.su[:-self.window]; del self.sf[:-self.window]
        return cu, cf


def limb_caps(mc, mm, vid, frame, max_gap=5, **kw):
    """Batch form of LimbCalibrator for the experiments: one calibrator per video segment, frames in order."""
    N = len(vid); cu = np.empty(N, np.float32); cf = np.empty(N, np.float32)
    order = np.lexsort((frame, vid)); cal = LimbCalibrator(**kw); prev = None
    for r in order:
        if prev is None or vid[r] != vid[prev] or frame[r] - frame[prev] > max_gap:
            cal.reset()
        cu[r], cf[r] = cal.step(mc[r, :, 0], mm[r, :, 0]); prev = r
    return cu, cf


def decode_modes(mc, mm, w=STRUCT, Q=0, chunk=1500, cap_u=None, cap_f=None):
    """Structure at mode level.  Returns pred (N,8,2); with Q>0 also (cfg_pos (N,Q,6,2) [lsh,rsh,lel,rel,lwr,rwr],
    cfg_score (N,Q), hip_pos (N,M*M,2,2), hip_score (N,M*M))."""
    N, _, M, _ = mc.shape
    u = np.log(mm + 1e-4)
    if M not in _IDX:
        _IDX[M] = np.array(list(itertools.product(range(M), repeat=3)))
    idx = _IDX[M]; C = len(idx)
    r0 = w.get("r0", 0.06) * B
    rep = lambda a, b: np.exp(-(np.linalg.norm(a - b, axis=-1) / r0) ** 2)
    pred = np.empty((N, 8, 2), np.float32)
    outQ = [] if Q else None
    pw = w.get("pair", {})
    for a0 in range(0, N, chunk):
        sl = slice(a0, min(N, a0 + chunk)); n = sl.stop - sl.start
        arms = []
        for sh, el, wr in ARMS:
            Sx, E, Wr = mc[sl, sh][:, idx[:, 0]], mc[sl, el][:, idx[:, 1]], mc[sl, wr][:, idx[:, 2]]
            s = u[sl, sh][:, idx[:, 0]] + u[sl, el][:, idx[:, 1]] + u[sl, wr][:, idx[:, 2]]
            if w.get("len"):
                ua, fa = np.linalg.norm(Sx - E, axis=-1), np.linalg.norm(E - Wr, axis=-1)
                cap = w.get("cap", 0.35) * B
                cu_ = cap if cap_u is None else cap_u[sl][:, None]; cf_ = cap if cap_f is None else cap_f[sl][:, None]
                s = s - w["len"] * (np.minimum(np.maximum(ua - cu_, 0) ** 2, w.get("len_max", 1e9) * (0.05 * B) ** 2) + np.minimum(np.maximum(fa - cf_, 0) ** 2, w.get("len_max", 1e9) * (0.05 * B) ** 2)) / (0.05 * B) ** 2
            arms.append((s, Sx, E, Wr))
        (sl_, Sl, El, Wl), (sr_, Sr, Er, Wr_) = arms
        tot = sl_[:, :, None] + sr_[:, None, :]
        if pw.get("sh"): tot = tot - pw["sh"] * rep(Sl[:, :, None], Sr[:, None])
        if pw.get("el"): tot = tot - pw["el"] * rep(El[:, :, None], Er[:, None])
        if pw.get("wr"): tot = tot - pw["wr"] * rep(Wl[:, :, None], Wr_[:, None])
        if w.get("side"):
            own_l = np.linalg.norm(El - Sl, axis=-1); own_r = np.linalg.norm(Er - Sr, axis=-1)
            a = np.linalg.norm(El[:, :, None] - Sr[:, None], axis=-1); b = np.linalg.norm(Er[:, None] - Sl[:, :, None], axis=-1)
            tot = tot - w["side"] * (np.maximum(own_l[:, :, None] - a, 0) + np.maximum(own_r[:, None] - b, 0)) / B * 10
        flat = tot.reshape(n, -1); best = flat.argmax(1); i, j = np.unravel_index(best, (C, C)); ar = np.arange(n)
        pred[sl, 0], pred[sl, 2], pred[sl, 4] = Sl[ar, i], El[ar, i], Wl[ar, i]
        pred[sl, 1], pred[sl, 3], pred[sl, 5] = Sr[ar, j], Er[ar, j], Wr_[ar, j]
        Hs = u[sl, 6][:, :, None] + u[sl, 7][:, None, :]
        if pw.get("hip"): Hs = Hs - pw["hip"] * rep(mc[sl, 6][:, :, None], mc[sl, 7][:, None])
        hb = Hs.reshape(n, -1).argmax(1); ha, hb2 = np.unravel_index(hb, (M, M))
        pred[sl, 6], pred[sl, 7] = mc[sl, 6][ar, ha], mc[sl, 7][ar, hb2]
        if Q:
            q = min(Q, flat.shape[1])
            top = np.argpartition(-flat, q - 1, axis=1)[:, :q]
            sc = np.take_along_axis(flat, top, 1); o = np.argsort(-sc, 1); top = np.take_along_axis(top, o, 1); sc = np.take_along_axis(sc, o, 1)
            ti, tj = np.unravel_index(top, (C, C)); rr = ar[:, None]
            pos = np.stack([Sl[rr, ti], Sr[rr, tj], El[rr, ti], Er[rr, tj], Wl[rr, ti], Wr_[rr, tj]], 2)
            hi, hj = np.meshgrid(np.arange(M), np.arange(M), indexing="ij")
            hpos = np.stack([mc[sl, 6][:, hi.ravel()], mc[sl, 7][:, hj.ravel()]], 2)
            outQ.append((pos, sc, hpos, Hs.reshape(n, -1)))
    if Q:
        return pred, tuple(np.concatenate([o[i] for o in outQ]) for i in range(4))
    return pred


def wrist_terms(pos, mc, mm, kappa=0.0, r_alt=0.18, with_alt=False):
    """Per configuration: log-mass of the wrist modes it uses (N,Q,2) and, if kappa > 0, the shared-evidence bonus (N,Q)
    used while the wrists are legitimately together: log(own + kappa*other channel at the same place) - log(own)."""
    N, Q = pos.shape[:2]
    wu = np.empty((N, Q, 2), np.float32); pb = np.zeros((N, Q), np.float32) if kappa else None
    alt = np.zeros((N, Q, 2), np.float32)
    for wi, (jj, oj) in enumerate(((4, 5), (5, 4))):
        d_own = np.linalg.norm(pos[:, :, jj][:, :, None] - mc[:, jj][:, None], axis=-1)                    # (N,Q,M)
        wu[:, :, wi] = np.log(np.take_along_axis(np.broadcast_to(mm[:, jj][:, None], d_own.shape), d_own.argmin(-1)[..., None], 2)[..., 0] + 1e-4)
        alt[:, :, wi] = np.where(d_own > r_alt * B, mm[:, jj][:, None], 0).max(-1)
        if kappa:
            d_oth = np.linalg.norm(pos[:, :, jj][:, :, None] - mc[:, oj][:, None], axis=-1)
            own = np.where(d_own <= 0.06 * B, mm[:, jj][:, None], 0).sum(-1); oth = np.where(d_oth <= 0.06 * B, mm[:, oj][:, None], 0).sum(-1)
            pb += np.log(own + kappa * oth + 1e-4) - np.log(own + 1e-4)
    return (wu, pb, alt) if with_alt else (wu, pb)


class ArmTracker:
    """Causal multi-hypothesis selection for the six arm joints (see module text).  Positions must be in ONE common frame
    (image pixels), because the crop moves with the person.  step() is called once per frame."""
    NEG = -1e9

    def __init__(self, K=8, lam=3.0, Dn=0.18, vmax=0.1, amax=0.12, w=1.0, sigma=0.1, cap=4.0, coh=0.08, hold=False, c_miss=2.5,
                 max_hold=5, contact=True, keep_history=False, beta=0.0):
        self.beta = beta
        self.K, self.lam, self.Dn, self.vmax, self.amax, self.w, self.sigma, self.cap = K, lam, Dn, vmax, amax, w, sigma, cap
        self.coh, self.hold, self.c_miss, self.max_hold, self.contact, self.keep = coh, hold, c_miss, max_hold, contact, keep_history
        self.reset()

    def reset(self):
        self.Hpos = None; self.hist = []; self.Bprev = None

    def step(self, pos, sc, wr_u, Bimg, pool_bonus=None, gap=1, alt=None):
        """pos (Q,6,2), sc (Q,), wr_u (Q,2), Bimg = body-box size in the common frame.  Returns (positions (6,2), state, held (2,))
        state: 0 apart, 1 together-legit, 2 together-dup."""
        Q = len(sc); K = self.K; NEG = self.NEG
        if self.Hpos is None:
            dW0 = np.linalg.norm(pos[:, 4] - pos[:, 5], axis=-1) / Bimg
            tog0 = (dW0 < self.Dn) & self.contact
            sc0 = sc - self.lam * tog0 - (self.beta * alt.sum(-1) * tog0 if (alt is not None and self.beta) else 0)
            top = np.argsort(-sc0)[:K]
            self.Hpos = pos[top].astype(np.float64); self.Hsc = sc0[top] - sc0[top[0]]; self.Hst = np.where(tog0[top], 2, 0)
            self.Hhold = np.zeros((len(top), 2), int); self.Hvel = np.zeros((len(top), 2, 2)); self.Bprev = Bimg
            if self.keep: self.hist.append((self.Hpos.copy(), np.zeros(len(top), int), self.Hst.copy()))
            return self.Hpos[0].copy(), int(self.Hst[0]), np.zeros(2, bool)
        Hpos, Hsc, Hst, Hhold, Hvel = self.Hpos, self.Hsc, self.Hst, self.Hhold, self.Hvel
        Bm = 0.5 * (self.Bprev + Bimg); Kc = len(Hsc); O = 3 if self.hold else 1
        P = np.broadcast_to(pos[None, :, None], (Kc, Q, O, 6, 2)).copy()
        un = np.broadcast_to(sc[None, :, None], (Kc, Q, O)).copy()
        if self.hold:
            for o, (wi, jj) in ((1, (0, 4)), (2, (1, 5))):
                P[:, :, o, jj] = Hpos[:, None, jj]
                un[:, :, o] = np.where((Hhold[:, wi] >= self.max_hold)[:, None], NEG, un[:, :, o] - wr_u[None, :, wi] - self.c_miss)
        dj = np.linalg.norm(P - Hpos[:, None, None], axis=-1)
        tot = Hsc[:, None, None] + un - self.w * np.minimum((dj / (self.sigma * np.sqrt(gap) * Bm)) ** 2, self.cap).sum(-1)
        if self.contact:
            tog = np.linalg.norm(P[..., 4, :] - P[..., 5, :], axis=-1) / Bimg < self.Dn
            cont = np.ones(tot.shape, bool)
            for wi, jj in ((0, 4), (1, 5)):
                resid = np.linalg.norm(P[..., jj, :] - Hpos[:, None, None, jj, :] - Hvel[:, None, None, wi, :] * gap, axis=-1)
                cont &= (dj[..., jj] <= self.vmax * gap * Bm) | (resid <= self.amax * gap * Bm)
            if self.coh:
                rel = np.linalg.norm((P[..., 4, :] - Hpos[:, None, None, 4, :]) - (P[..., 5, :] - Hpos[:, None, None, 5, :]), axis=-1)
                cont |= (Hst == 1)[:, None, None] & (rel <= self.coh * gap * Bm)
            legit = tog & cont & (Hst != 2)[:, None, None]
            nst = np.where(tog, np.where(legit, 1, 2), 0)
            tot = tot - self.lam * (nst == 2)
            if alt is not None and self.beta:                     # together, but a wrist channel still has evidence somewhere else
                tot = tot - self.beta * np.where(nst != 0, alt.sum(-1)[None, :, None], 0)
            if pool_bonus is not None:
                tot[:, :, 0] += np.where(nst[:, :, 0] == 1, pool_bonus[None, :], 0)
        else:
            nst = np.zeros(tot.shape, int)
        flat = tot.ravel(); cand = np.argsort(-flat)[:6 * K]
        kk, qq, oo = np.unravel_index(cand, tot.shape)
        nP, nS, nSt, nH, nV, nPar = [], [], [], [], [], []
        for i in range(len(cand)):
            if flat[cand[i]] <= NEG / 2: break
            p_ = P[kk[i], qq[i], oo[i]]; s_ = int(nst[kk[i], qq[i], oo[i]])
            if any(sj == s_ and np.abs(pj - p_).max() < 1e-3 for pj, sj in zip(nP, nSt)):
                continue
            hh = np.zeros(2, int); vv = (p_[4:6] - Hpos[kk[i], 4:6]) / gap
            if oo[i] == 1: hh[0] = Hhold[kk[i], 0] + 1; vv[0] = 0
            if oo[i] == 2: hh[1] = Hhold[kk[i], 1] + 1; vv[1] = 0
            nP.append(p_); nS.append(flat[cand[i]]); nSt.append(s_); nH.append(hh); nV.append(vv); nPar.append(kk[i])
            if len(nP) >= K: break
        self.Hpos = np.stack(nP); self.Hsc = np.array(nS) - nS[0]; self.Hst = np.array(nSt); self.Hhold = np.stack(nH); self.Hvel = np.stack(nV)
        self.Bprev = Bimg
        if self.keep: self.hist.append((self.Hpos.copy(), np.array(nPar), self.Hst.copy()))
        return self.Hpos[0].copy(), int(self.Hst[0]), self.Hhold[0] > 0

    def path(self):
        """Offline: positions of the best final hypothesis traced back through time (needs keep_history=True)."""
        out = []; q = 0
        for hp, par, hs in reversed(self.hist):
            out.append((hp[q], int(hs[q]))); q = par[q]
        return out[::-1]


class HipSelector:
    """Causal max-product choice among the M*M hip configurations (no contact logic)."""

    def __init__(self, w=1.0, sigma=0.1, cap=4.0):
        self.w, self.sigma, self.cap = w, sigma, cap; self.reset()

    def reset(self):
        self.delta = None

    def step(self, hpos, hsc, Bimg, gap=1):
        if self.delta is None:
            self.delta = hsc - hsc.max()
        else:
            d = np.linalg.norm(hpos[None] - self.prev[:, None], axis=-1) / (self.sigma * np.sqrt(gap) * 0.5 * (self.Bprev + Bimg))
            m = self.delta[:, None] - self.w * np.minimum(d ** 2, self.cap).sum(-1)
            self.delta = hsc + m.max(0); self.delta = self.delta - self.delta.max()
        self.prev = hpos.astype(np.float64); self.Bprev = Bimg
        return hpos[int(self.delta.argmax())]


def to_img(pos, s, x0):
    """crop px -> common frame.  pos (N,...,2), s (N,), x0 (N,2):  img = crop / s + x0"""
    sh = (len(s),) + (1,) * (pos.ndim - 2)
    return pos / s.reshape(sh + (1,)) + x0.reshape(sh + (2,))


def prepare(mc, mm, vid, frame, wS=STRUCT, Q=32, max_gap=5, limb=None, ghost=None):
    """Per-frame part (no time): limb caps (if `limb` is a dict of LimbCalibrator options) and the Q best arm configurations."""
    cu = cf = None
    if limb is not None:
        cu, cf = limb_caps(mc, mm, vid, frame, max_gap=max_gap, **limb)
    _, (pos, sc, hpos, hsc) = decode_modes(mc, mm, wS, Q=Q, cap_u=cu, cap_f=cf)
    if ghost is not None:                                  # E-V32c (failed, off by default): a wrist at its own hip counts less
        g, rh = ghost.get("gamma", 1.0), ghost.get("r", 0.15) * B
        hip = mc[:, 6:8, 0]
        for wi in (0, 1):
            sc = sc - g * (np.linalg.norm(pos[:, :, 4 + wi] - hip[:, None, wi], axis=-1) < rh)
    return dict(pos=pos, sc=sc, hpos=hpos, hsc=hsc, cap_u=cu, cap_f=cf)


def run_track(prep, mc, mm, s, x0, vid, frame, kappa=0.3, max_gap=5, mode="filter", lag=0, **kw):
    """Time part: ArmTracker + HipSelector over every video in the arrays.  Returns pred (N,8,2) crop px and info."""
    N = len(s); pred = np.empty((N, 8, 2), np.float32)
    pos, sc, hpos, hsc = prep["pos"], prep["sc"], prep["hpos"], prep["hsc"]
    wu, pb, alt = wrist_terms(pos, mc, mm, kappa, with_alt=True)
    Bimg = B / s; pim = to_img(pos, s, x0); him = to_img(hpos, s, x0)
    state = np.zeros(N, np.int8); held = np.zeros((N, 2), bool)
    order = np.lexsort((frame, vid)); cfg = dict(TRACK); cfg.update(kw)
    trk = ArmTracker(keep_history=mode != "filter", **cfg); hip = HipSelector(cfg["w"], cfg["sigma"], cfg["cap"])
    start = 0
    while start < N:
        end = start
        while end + 1 < N and vid[order[end + 1]] == vid[order[start]] and frame[order[end + 1]] - frame[order[end]] <= max_gap:
            end += 1
        rows = order[start:end + 1]; trk.reset(); hip.reset()
        for t, r in enumerate(rows):
            gap = 1 if t == 0 else max(1, int(frame[r] - frame[rows[t - 1]]))
            p6, st, hl = trk.step(pim[r], sc[r], wu[r], Bimg[r], None if pb is None else pb[r], gap, alt[r])
            pred[r, :6] = (p6 - x0[r]) * s[r]; state[r] = st; held[r] = hl
            pred[r, 6:] = (hip.step(him[r], hsc[r], Bimg[r], gap) - x0[r]) * s[r]
            if mode == "lag" and lag > 0 and t >= lag:
                q = 0
                for tt in range(t, t - lag, -1):
                    q = trk.hist[tt][1][q]
                rr = rows[t - lag]; pred[rr, :6] = (trk.hist[t - lag][0][q] - x0[rr]) * s[rr]; state[rr] = trk.hist[t - lag][2][q]
        if mode == "smooth":
            for r, (p6, st) in zip(rows, trk.path()):
                pred[r, :6] = (p6 - x0[r]) * s[r]; state[r] = st
        elif mode == "lag" and lag > 0:
            pth = trk.path()
            for t in range(max(0, len(rows) - lag), len(rows)):
                r = rows[t]; pred[r, :6] = (pth[t][0] - x0[r]) * s[r]; state[r] = pth[t][1]
        start = end + 1
    return pred, {"state": state, "held": held}


def select_track(mc, mm, s, x0, vid, frame, wS=STRUCT, Q=32, kappa=0.3, max_gap=5, mode="filter", lag=0, limb=None, ghost=None, **kw):
    """Batch use (experiments): prepare() + run_track().  mode 'smooth' = offline backtrace, 'lag' = fixed delay."""
    prep = prepare(mc, mm, vid, frame, wS, Q, max_gap, limb, ghost)
    return run_track(prep, mc, mm, s, x0, vid, frame, kappa, max_gap, mode, lag, **kw)


class LiveSelector:
    """The whole chain frame by frame, one state per tracked person.  HPMMultiPerson.infer calls
        sel(cand, prob, params, ids, t)     cand (P,8,n,2) crop px, prob (P,8,n), params [(x0, y0, scale)], ids, t seconds
    and gets (P,8,2) crop px back.  self.last[id] = {'state': 0 apart / 1 together-legit / 2 together-dup, 'held', 'gap'}.
    Time: the tracker's motion limits were set at 15 fps (UTD); `gap` = elapsed time in units of 1/fps_ref, so other frame
    rates use the same limits per second.  A pause longer than max_gap_s, or a box that jumps by more than its own size,
    starts a new track (and a new limb calibration only on reset())."""
    stateful = True

    def __init__(self, kappa=LIVE_DEFAULT["kappa"], beta=LIVE_DEFAULT["beta"], Q=LIVE_DEFAULT["Q"], limb=LIVE_DEFAULT["limb"],
                 wS=None, fps_ref=15.0, max_gap_s=0.4, **track_kw):
        self.kappa, self.beta, self.Q, self.limb, self.fps_ref, self.max_gap_s = kappa, beta, Q, limb, fps_ref, max_gap_s
        self.wS = dict(STRUCT) if wS is None else wS
        self.cfg = dict(TRACK); self.cfg.update(track_kw); self.cfg["beta"] = beta
        self.P = {}; self.last = {}; self.n = 0

    def reset(self, tid=None):
        if tid is None:
            self.P.clear()
        else:
            self.P.pop(tid, None)

    def _new(self):
        return dict(trk=ArmTracker(**self.cfg), hip=HipSelector(self.cfg["w"], self.cfg["sigma"], self.cfg["cap"]),
                    cal=LimbCalibrator(**self.limb) if self.limb is not None else None, t=None, n=0, box=None)

    def __call__(self, cand, prob, params, ids, t=None, units=None):
        out = np.empty((len(ids), 8, 2), np.float32); self.last = {}
        for k, tid in enumerate(ids):
            st = self.P.setdefault(tid, self._new())
            x0, y0, sc_ = (float(v) for v in params[k]); off = np.array([x0, y0])
            u = 1.0 if units is None else float(units[k])        # zoomed crop (upper-body box): whole-body box side / this box side
            if u != 1.0:                                          # work in the coordinates a whole-body crop would have, so every
                off = off + 64.0 * (1.0 - u) / sc_; sc_ = sc_ / u  # B-relative limit below keeps its body-relative meaning
            Bimg = B / sc_
            ctr = off + 64.0 / sc_; gap = 1.0
            if st["n"]:
                gap = 1.0 if (t is None or st["t"] is None) else (t - st["t"]) * self.fps_ref
                jumped = st["box"] is not None and np.linalg.norm(ctr - st["box"][:2]) > max(st["box"][2], 128.0 / sc_)
                if gap <= 0 or gap > self.max_gap_s * self.fps_ref or jumped:
                    st["trk"].reset(); st["hip"].reset(); st["n"] = 0; gap = 1.0
                gap = float(min(max(gap, 0.25), 5.0))
            ck = cand[k:k + 1] if u == 1.0 else (cand[k:k + 1] - 64.0) / u + 64.0   # E-V33 preliminary: body-relative blob radius worked better
            mc, mm = modes(ck, prob[k:k + 1])
            cu = cf = None
            if st["cal"] is not None:
                a, b = st["cal"].step(mc[0, :, 0], mm[0, :, 0]); cu, cf = np.array([a], np.float32), np.array([b], np.float32)
            _, (pos, sc, hpos, hsc) = decode_modes(mc, mm, self.wS, Q=self.Q, cap_u=cu, cap_f=cf)
            wu, pb, alt = wrist_terms(pos, mc, mm, self.kappa, with_alt=True)
            p6, state, held = st["trk"].step(pos[0] / sc_ + off, sc[0], wu[0], Bimg, None if pb is None else pb[0], gap, alt[0])
            h2 = st["hip"].step(hpos[0] / sc_ + off, hsc[0], Bimg, gap)
            out[k, :6] = (p6 - off) * sc_; out[k, 6:] = (h2 - off) * sc_
            if u != 1.0:
                out[k] = (out[k] - 64.0) * u + 64.0
            st["t"] = t; st["n"] += 1; st["box"] = (ctr[0], ctr[1], 128.0 / sc_)
            self.last[tid] = dict(state=int(state), held=held, gap=gap, cap_fore=None if cf is None else float(cf[0]) / B)
        self.n += 1
        return out


class JointFilter:
    """E-V28 choice D, online: outlier gate + One-Euro filter (Casiez et al. 2012), per person.
    gate: a joint that jumps by more than g torso lengths in one frame is held for that frame; if it is still far in the
    next frame the move is real and is accepted (one frame of delay on real fast moves, one-frame flips removed).
    One-Euro: cutoff = min_cutoff + beta * speed (torso lengths per second).  Input / output: (8,2) image px.
    The caller keeps the unfiltered positions; this only returns the filtered copy."""

    def __init__(self, min_cutoff=1.0, beta=0.3, d_cutoff=1.0, g=0.6, max_gap_s=0.4, torso_win=30):
        self.min_cutoff, self.beta, self.d_cutoff, self.g, self.max_gap_s, self.torso_win = min_cutoff, beta, d_cutoff, g, max_gap_s, torso_win
        self.reset()

    def reset(self):
        self.prev_gate = None; self.held = np.zeros(8, bool); self.x = None; self.dx = None; self.t = None; self.tor = []

    def torso(self, xy):
        self.tor.append(float(np.linalg.norm((xy[0] + xy[1]) / 2 - (xy[6] + xy[7]) / 2))); del self.tor[:-self.torso_win]
        return max(float(np.median(self.tor)), 1e-3)

    def step(self, xy, t, torso=None):
        xy = np.asarray(xy, np.float64)
        if not np.isfinite(xy).all() or (self.t is not None and not (0 < t - self.t <= self.max_gap_s)):
            self.reset()
            if not np.isfinite(xy).all():
                return np.full((8, 2), np.nan)
        T = self.torso(xy) if torso is None else float(torso)
        if self.x is None:
            self.prev_gate = xy.copy(); self.x = xy.copy(); self.dx = np.zeros_like(xy); self.t = t
            return xy.copy()
        dt = t - self.t
        z = xy.copy()
        jump = np.linalg.norm(z - self.prev_gate, axis=-1) / T > self.g
        hold = jump & ~self.held
        z[hold] = self.prev_gate[hold]; self.held = hold; self.prev_gate = z.copy()
        alpha = lambda fc: 1.0 / (1.0 + 1.0 / (2 * np.pi * fc * dt))
        dx = (z - self.x) / dt
        ad = alpha(self.d_cutoff); dxh = ad * dx + (1 - ad) * self.dx
        fc = self.min_cutoff + self.beta * np.linalg.norm(dxh, axis=-1, keepdims=True) / T
        a = alpha(fc); xh = a * z + (1 - a) * self.x
        self.x, self.dx, self.t = xh, dxh, t
        return xh.copy()
