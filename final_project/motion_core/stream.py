"""Real-time (causal) side of the same engine: one frame in, one analysed frame out.

Offline (post.postprocess) may look at future frames; real-time cannot. Differences, on purpose:
  - smoothing: One-Euro filter (causal, adapts to speed) instead of Savitzky-Golay
  - gaps: the last good value is held for <= max_hold_s, then the joint is reported missing
  - canonical axes: estimated from the first `calib_s` seconds, then fixed
Everything downstream (angles, relations, speed, tempo, saved .adm format) is the shared code,
so a recorded live session can be re-analysed offline and compared like any video.
"""
import time
import numpy as np
from collections import deque
from .skeleton import J, LOWER
from .features import angles as _angles, relations as _relations, motion_tempo
from .motion import Motion


class OneEuro:
    """Casiez et al. 2012. Vectorised over any array shape. Times in seconds."""
    def __init__(self, min_cutoff=0.5, beta=5.0, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.dc, dt)
        self.dx = np.where(np.isfinite(dx), a_d * dx + (1 - a_d) * self.dx, self.dx)
        cutoff = self.mc + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        new = a * x + (1 - a) * self.x
        self.x = np.where(np.isfinite(new), new, self.x)
        self.t = t
        return self.x.copy()


class StreamProcessor:
    def __init__(self, posture="standing", min_conf=0.5, max_hold_s=0.25, calib_s=1.0,
                 tempo_window_s=8.0, tempo_every_s=1.0, one_euro=(0.5, 5.0)):
        # one_euro (min_cutoff Hz, beta): tuned on synthetic 120 BPM arm swing + 1 cm jitter (tests.run_stream)
        self.posture = posture
        self.min_conf, self.max_hold_s, self.calib_s = min_conf, max_hold_s, calib_s
        self.filt = OneEuro(*one_euro)
        self.last_seen = np.full(17, -np.inf)
        self.held = np.full((17, 3), np.nan)
        self.R = self.origin = None
        self.frame_mode = None
        self.calib = []
        self.prev = None                          # (t, canonical xyz)
        self.sw = None
        self.speed_buf = deque()
        self.tempo_every_s, self.tempo_window_s = tempo_every_s, tempo_window_s
        self.next_tempo_t, self.tempo = None, {"bpm": None, "strength": 0.0}
        self.rec = {"t": [], "xyz": [], "conf": [], "xy": [], "ms": []}
        self.tracked = [k for k in range(17) if not (posture == "seated" and k in LOWER)]

    def _calibrate(self):
        from .post import body_frame
        a = np.array(self.calib)
        self.R, self.origin, self.frame_mode = body_frame(a)
        self.sw = float(np.nanmedian(np.linalg.norm(a[:, J["l_shoulder"]] - a[:, J["r_shoulder"]], axis=-1)))

    def push(self, t, xyz, conf, xy=None):
        """xyz (17,3) metres, y up (MediaPipe world after the capture sign flip); conf (17,).
        Returns a dict for display, or {'calibrating': True} during the first calib_s seconds."""
        t0 = time.perf_counter()
        x = np.array(xyz, dtype=np.float64)
        ok = np.isfinite(x).all(-1) & (np.asarray(conf) >= self.min_conf)
        x[~ok] = np.nan
        raw = x.copy()                                    # the model's own estimate (low confidence -> missing)
        self.last_seen[ok] = t
        self.held[ok] = x[ok]
        hold = ~ok & (t - self.last_seen <= self.max_hold_s)
        x[hold] = self.held[hold]                         # short dropouts: hold last value
        x = self.filt(x, t)
        x[~(ok | hold)] = np.nan                          # long dropouts stay missing
        valid = np.isfinite(x).all(-1)
        # per joint: 0 observed, 1 held from the previous observation (prediction), 2 missing
        self._state = np.where(ok, 0, np.where(hold, 1, 2)).astype(np.int8)
        self._raw = raw

        if self.R is None:
            if valid[[J["l_shoulder"], J["r_shoulder"]]].all():     # hips optional (body_frame falls back)
                self.calib.append(x)
            self.rec_append(t, x, conf, xy, t0)
            if self.calib and (t - self.rec["t"][0] >= self.calib_s) and len(self.calib) >= 5:
                self._calibrate()
            return {"calibrating": True, "t": t, "valid": valid}

        c = (x - self.origin) @ self.R.T
        out = {"calibrating": False, "t": t, "xyz": c, "valid": valid}
        ang = _angles(c[None], self.posture)
        out["angles"] = {k: float(v[0]) for k, v in ang.items()}
        out["relations"] = {k: float(v[0]) for k, v in _relations(c[None], self.sw).items()}
        if self.prev is not None:
            dt = max(t - self.prev[0], 1e-3)
            sp = np.linalg.norm(c - self.prev[1], axis=-1) / dt / self.sw
            up = [k for k in self.tracked if k not in LOWER]
            us = float(np.nanmean(sp[up])) if np.isfinite(sp[up]).any() else np.nan
            out["upper_speed"] = us
            self.speed_buf.append((t, us))
            while self.speed_buf and t - self.speed_buf[0][0] > self.tempo_window_s:
                self.speed_buf.popleft()
        self.prev = (t, c)
        if self.next_tempo_t is None or t >= self.next_tempo_t:     # tempo: cheap, but not every frame
            self.next_tempo_t = t + self.tempo_every_s
            if len(self.speed_buf) > 10:
                ts = np.array([a for a, _ in self.speed_buf]); vs = np.array([b for _, b in self.speed_buf])
                fps = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-3)
                grid = np.arange(ts[0], ts[-1], 1 / fps)
                self.tempo = motion_tempo(np.interp(grid, ts, np.nan_to_num(vs, nan=np.nanmean(vs))), fps)
        out["tempo"] = self.tempo
        self.rec_append(t, x, conf, xy, t0)
        out["post_ms"] = self.rec["ms"][-1]
        return out

    def rec_append(self, t, x, conf, xy, t0):
        self.rec.setdefault("raw", []).append(getattr(self, "_raw", np.full((17, 3), np.nan)))
        self.rec.setdefault("state", []).append(getattr(self, "_state", np.full(17, 2, np.int8)))
        self.rec["t"].append(t); self.rec["xyz"].append(x); self.rec["conf"].append(np.asarray(conf, float))
        self.rec["xy"].append(np.full((17, 2), np.nan) if xy is None else np.asarray(xy, float))
        self.rec["ms"].append((time.perf_counter() - t0) * 1000)

    def states(self):
        """The four kinds of coordinates kept apart (RT-V02): raw model estimate, filtered value, which joints
        were held from the previous frame (prediction) and which were missing.  Source axes, metres."""
        r = self.rec
        return dict(t=np.array(r["t"]), raw=np.array(r["raw"]), filtered=np.array(r["xyz"]),
                    state=np.array(r["state"]), conf=np.array(r["conf"]),
                    state_codes=np.array(["observed", "held_from_previous", "missing"]),
                    filter=np.array([self.filt.mc, self.filt.beta]))

    def to_motion(self, source="live", music=None, chair=None, labels=None):
        """Everything pushed so far as a raw Motion (source axes, filtered). Save it, then
        post.postprocess() it offline exactly like a video."""
        r = self.rec
        return Motion(xyz=np.array(r["xyz"]), t=np.array(r["t"]), conf=np.array(r["conf"]),
                      xy=np.array(r["xy"]), posture=self.posture, source=source, origin="mediapipe_world_live",
                      music=music or {}, chair=chair or {}, labels=labels or [],
                      meta={"live": {"frame_mode": self.frame_mode, "one_euro": [self.filt.mc, self.filt.beta], "post_ms_median":
                                     float(np.median(r["ms"])) if r["ms"] else None}})
