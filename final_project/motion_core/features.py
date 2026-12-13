"""Motion descriptors that mean the same thing for standing and seated dance.
All lengths are divided by shoulder width so different bodies and cameras compare."""
import numpy as np
from scipy.signal import find_peaks
from .skeleton import J, LOWER

UP = np.array([0.0, 1.0, 0.0])


def _angle(a, b, c):
    """angle at b (degrees) between b->a and b->c."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _vec_angle(u, v):
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def angles(x, posture="standing"):
    """x: (T,17,3) canonical (y up). Works for one frame too (T=1). Degrees."""
    P = lambda n: x[:, J[n]]
    pel = (P("l_hip") + P("r_hip")) / 2
    neck = (P("l_shoulder") + P("r_shoulder")) / 2
    trunk = neck - pel
    # pelvis unseen (close webcam, seated behind a desk): measure arms against "up" instead of the trunk
    no_pel = ~np.isfinite(trunk).all(-1)
    trunk = np.where(no_pel[:, None], UP[None], trunk)
    ang = {
        "l_elbow": _angle(P("l_shoulder"), P("l_elbow"), P("l_wrist")),
        "r_elbow": _angle(P("r_shoulder"), P("r_elbow"), P("r_wrist")),
        # arm elevation: 0 = arm along the trunk pointing down, 180 = straight up
        "l_arm_elev": _vec_angle(P("l_elbow") - P("l_shoulder"), -trunk),
        "r_arm_elev": _vec_angle(P("r_elbow") - P("r_shoulder"), -trunk),
        "trunk_tilt": np.where(no_pel, np.nan, _vec_angle(trunk, UP[None])),
        "trunk_twist": np.degrees(np.arctan2(
            np.cross(P("r_hip") - P("l_hip"), P("r_shoulder") - P("l_shoulder"))[:, 1],
            ((P("r_hip") - P("l_hip")) * (P("r_shoulder") - P("l_shoulder"))).sum(-1))),
        "head_tilt": _vec_angle(P("nose") - neck, trunk),
        "l_knee": _angle(P("l_hip"), P("l_knee"), P("l_ankle")),
        "r_knee": _angle(P("r_hip"), P("r_knee"), P("r_ankle")),
        "l_hip": _vec_angle(P("l_knee") - P("l_hip"), -trunk),
        "r_hip": _vec_angle(P("r_knee") - P("r_hip"), -trunk),
    }
    if posture == "seated":                           # lower body is not analysed seated
        for k in ("l_knee", "r_knee", "l_hip", "r_hip"):
            ang[k] = np.full(len(x), np.nan)
    return ang


def relations(x, sw):
    """Body-size-free relations between joints (lengths / shoulder width sw)."""
    P = lambda n: x[:, J[n]]
    neck = (P("l_shoulder") + P("r_shoulder")) / 2
    return {
        "wrist_gap": np.linalg.norm(P("l_wrist") - P("r_wrist"), axis=-1) / sw,
        "l_wrist_height": ((P("l_wrist") - P("l_shoulder")) @ UP) / sw,
        "r_wrist_height": ((P("r_wrist") - P("r_shoulder")) @ UP) / sw,
        "l_wrist_reach": np.linalg.norm(P("l_wrist") - P("l_shoulder"), axis=-1) / sw,
        "r_wrist_reach": np.linalg.norm(P("r_wrist") - P("r_shoulder"), axis=-1) / sw,
        # >0 when the wrist is past the body midline on the other side (arm cross); canonical x = dancer's left
        "l_wrist_cross": -((P("l_wrist") - neck) @ np.array([1.0, 0, 0])) / sw,
        "r_wrist_cross": ((P("r_wrist") - neck) @ np.array([1.0, 0, 0])) / sw,
        "wrist_to_head": np.minimum(np.linalg.norm(P("l_wrist") - P("nose"), axis=-1),
                                    np.linalg.norm(P("r_wrist") - P("nose"), axis=-1)) / sw,
    }


def features(m):
    x = m.xyz
    P = lambda n: x[:, J[n]]
    sw = np.nanmedian(np.linalg.norm(P("l_shoulder") - P("r_shoulder"), axis=-1))
    dt = 1.0 / m.fps
    ang = angles(x, m.posture)

    vel = np.gradient(x, dt, axis=0) / sw             # shoulder widths per second
    acc = np.gradient(vel, dt, axis=0)
    speed = np.linalg.norm(vel, axis=-1)              # (T, 17)
    accel = np.linalg.norm(acc, axis=-1)

    rel = relations(x, sw)
    tracked = [k for k in m.tracked]
    upper_speed = np.nanmean(speed[:, [k for k in tracked if k not in LOWER]], axis=1)
    return {"angles": ang, "relations": rel, "speed": speed, "accel": accel,
            "upper_speed": upper_speed, "shoulder_width_m": float(sw), "fps": m.fps}


def motion_tempo(upper_speed, fps, bpm_range=(60, 180), min_strength=0.3):
    """Tempo from the motion alone: autocorrelation of the speed envelope.
    Dance moves are often on every beat or every other beat, so the returned BPM can be half or
    double the music BPM. Reported as a measurement, not as the music tempo."""
    s = np.nan_to_num(upper_speed - np.nanmean(upper_speed))
    if len(s) < 3 * fps:
        return {"bpm": None, "strength": 0.0}
    ac = np.correlate(s, s, "full")[len(s) - 1:]
    ac /= ac[0] + 1e-9
    lo, hi = max(2, int(fps * 60 / bpm_range[1])), min(len(ac) - 2, int(fps * 60 / bpm_range[0]))
    # a real tempo is a local peak of the autocorrelation inside the range, not its edge
    peaks = [L for L in range(lo, hi + 1) if ac[L] > ac[L - 1] and ac[L] >= ac[L + 1]]
    if not peaks:
        return {"bpm": None, "strength": 0.0}
    lag = max(peaks, key=lambda L: ac[L])
    if ac[lag] < min_strength:                    # a weak peak is not a tempo (same threshold as the web app)
        return {"bpm": None, "strength": round(float(ac[lag]), 3)}
    return {"bpm": round(60.0 * fps / lag, 1), "strength": round(float(ac[lag]), 3)}


def kinematic_beats(upper_speed, fps, min_gap_s=0.2):
    """Moments where the body pauses between moves = local minima of speed (AIST++ convention)."""
    s = np.nan_to_num(upper_speed, nan=np.nanmax(upper_speed))
    peaks, _ = find_peaks(-s, distance=max(1, int(min_gap_s * fps)), prominence=0.05 * np.ptp(s))
    return peaks / fps


def beat_alignment(kin_beats_s, music_beats_s, sigma_s=0.1):
    """Beat Align Score (AIST++ / Li et al. 2021): mean over music beats of exp(-d^2 / 2 sigma^2),
    d = distance to the nearest kinematic beat. 1 = every music beat has a movement accent on it."""
    kb, mb = np.asarray(kin_beats_s), np.asarray(music_beats_s)
    if len(kb) == 0 or len(mb) == 0:
        return None
    d = np.abs(mb[:, None] - kb[None]).min(1)
    return float(np.exp(-d ** 2 / (2 * sigma_s ** 2)).mean())


def _rng(a):
    a = a[np.isfinite(a)]
    return [round(float(np.percentile(a, 5)), 1), round(float(np.percentile(a, 95)), 1)] if len(a) else None


def summary(m, f=None):
    """One record per motion: what a dancer/teacher would want to know, comparable seated vs standing."""
    f = f or features(m)
    tr = m.tracked
    upper = [k for k in tr if k not in LOWER]
    out = {
        "posture": m.posture, "duration_s": round(float(m.t[-1] - m.t[0]), 2), "fps": round(m.fps, 2),
        "missing_ratio_tracked": round(float(1 - m.valid[:, tr].mean()), 4),
        "confidence_mean_tracked": round(float(np.nanmean(m.conf[:, tr])), 3),
        "range_of_motion_deg": {k: _rng(v) for k, v in f["angles"].items()},
        "relations_p5_p95": {k: _rng(v) for k, v in f["relations"].items()},
        "mean_speed_upper": round(float(np.nanmean(f["speed"][:, upper])), 3),
        "mean_speed_lower": (None if m.posture == "seated"
                             else round(float(np.nanmean(f["speed"][:, LOWER])), 3)),
        "peak_speed_wrists": round(float(np.nanpercentile(f["speed"][:, [J["l_wrist"], J["r_wrist"]]], 95)), 3),
        "motion_tempo": motion_tempo(f["upper_speed"], m.fps),
    }
    kb = kinematic_beats(f["upper_speed"], m.fps)
    out["kinematic_beats"] = len(kb)
    mb = m.music.get("beat_times")
    if mb is None and m.music.get("bpm"):
        off = m.music.get("offset_s", 0.0)
        mb = np.arange(off, m.t[-1] - m.t[0], 60.0 / m.music["bpm"])
    out["beat_alignment"] = None if mb is None else round(beat_alignment(kb, mb), 3)
    return out
