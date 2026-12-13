"""Post-processing shared by standing and seated motion.

Order (each step is logged in motion.meta["post"]):
  1. low-confidence points -> missing
  2. units -> metres (auto: median shoulder width > 3 means centimetres)
  3. resample onto a uniform time grid (real frame times, not nominal fps)
  4. fill gaps <= max_gap_s by linear interpolation; longer gaps stay NaN and valid=False
  5. Savitzky-Golay smoothing on each valid run
  6. canonical axes (right-handed, see body_frame; falls back to the shoulders when the hips are unseen):
     y = mean hip->shoulder direction (works seated and standing),
     x = towards the dancer's LEFT (right hip -> left hip, on the floor plane), z = x * y = the way the
     dancer faces; origin = pelvis (mid-hip) on the first valid frame. Seen from +z (in front of the dancer)
     the dancer's left is on the viewer's right, as in a normal (non-mirrored) video.
  7. seated: knees/ankles removed from `tracked` (kept in the file, never used for features)
"""
import numpy as np
from scipy.signal import savgol_filter
from .skeleton import J, LOWER


def _runs(mask):
    """start/end (exclusive) of True runs in a 1-D bool array."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _resample(m, fps):
    t0, t1 = m.t[0], m.t[-1]
    tg = np.arange(t0, t1 + 1e-9, 1.0 / fps)
    T, K = len(tg), m.xyz.shape[1]
    out = np.full((T, K, 3), np.nan)
    conf = np.zeros((T, K))
    near = np.abs(m.t[None, :] - tg[:, None]).argmin(1)          # nearest source frame per grid time
    for k in range(K):
        ok = np.isfinite(m.xyz[:, k]).all(-1)
        if ok.sum() < 2:
            continue
        for c in range(3):
            out[:, k, c] = np.interp(tg, m.t[ok], m.xyz[ok, k, c])
        conf[:, k] = m.conf[near, k]
        # a grid sample is only "measured" if the nearest source frame had this joint
        out[~ok[near], k] = np.nan
    return tg, out, conf, near


def _fill_short_gaps(xyz, t, max_gap_s):
    T, K, _ = xyz.shape
    filled = 0
    for k in range(K):
        ok = np.isfinite(xyz[:, k]).all(-1)
        for s, e in _runs(~ok):
            if s == 0 or e == T:
                continue                                          # no extrapolation at the ends
            if t[e] - t[s - 1] <= max_gap_s:
                w = (t[s:e] - t[s - 1]) / (t[e] - t[s - 1])
                xyz[s:e, k] = (1 - w)[:, None] * xyz[s - 1, k] + w[:, None] * xyz[e, k]
                filled += e - s
    return filled


def _smooth(xyz, fps, window_s, order=2):
    win = max(5, int(round(window_s * fps)) | 1)
    for k in range(xyz.shape[1]):
        ok = np.isfinite(xyz[:, k]).all(-1)
        for s, e in _runs(ok):
            if e - s >= win:
                xyz[s:e, k] = savgol_filter(xyz[s:e, k], win, order, axis=0)
    return win


TORSO_PER_SW = 1.3      # pelvis is about 1.3 shoulder widths below the shoulder line (used only when hips are unseen)


def body_frame(xyz, min_hip_frames=0.5):
    """Rotation R (rows = new x, y, z axes), origin, and which joints defined it.
    mode "hips": y = hip->shoulder, x = right hip -> left hip, origin = pelvis (normal case).
    mode "shoulders": the hips are out of view or unreliable in most frames (close webcam, seated behind a desk):
      y = the source's own up axis (+y, gravity-up for an upright camera), x = right -> left shoulder,
      origin = a pelvis estimate TORSO_PER_SW shoulder widths below the shoulder line.
    Both are right-handed with z = the way the dancer faces."""
    sh = np.isfinite(xyz[:, [J["l_shoulder"], J["r_shoulder"]]]).all(-1).all(-1)
    hp = np.isfinite(xyz[:, [J["l_hip"], J["r_hip"]]]).all(-1).all(-1)
    if not sh.any():
        raise ValueError("no frame where both shoulders were detected")
    neck = (xyz[:, J["l_shoulder"]] + xyz[:, J["r_shoulder"]]) / 2
    sw = float(np.nanmedian(np.linalg.norm(xyz[:, J["l_shoulder"]] - xyz[:, J["r_shoulder"]], axis=-1)))
    if (hp & sh).sum() >= max(1, min_hip_frames * sh.sum()):
        mode = "hips"
        pel = (xyz[:, J["l_hip"]] + xyz[:, J["r_hip"]]) / 2
        up = np.nanmean(neck - pel, 0)
        side = np.nanmean(xyz[:, J["l_hip"]] - xyz[:, J["r_hip"]], 0)
    else:
        mode = "shoulders"
        up = np.array([0.0, 1.0, 0.0])
        side = np.nanmean(xyz[:, J["l_shoulder"]] - xyz[:, J["r_shoulder"]], 0)
    up = up / np.linalg.norm(up)
    side = side - side.dot(up) * up
    side /= np.linalg.norm(side)
    R = np.stack([side, up, np.cross(side, up)])                       # det = +1 (proper rotation)
    if mode == "hips":
        first = np.flatnonzero(np.isfinite(pel).all(-1))[0]
        origin = pel[first]
    else:
        first = np.flatnonzero(sh)[0]
        origin = neck[first] - up * TORSO_PER_SW * sw
    return R, origin, mode


def _canonical_frame(xyz):
    R, o, _ = body_frame(xyz)
    return R, o


def postprocess(m, fps=30.0, min_conf=0.5, max_gap_s=0.25, smooth_s=0.20, canonical=True):
    log = {}
    xyz = m.xyz.copy()
    low = m.conf < min_conf
    xyz[low] = np.nan
    log["low_conf_points"] = int(low.sum())

    sw = np.nanmedian(np.linalg.norm(xyz[:, J["l_shoulder"]] - xyz[:, J["r_shoulder"]], axis=-1))
    scale = 0.01 if sw > 3 else 1.0
    xyz *= scale
    log["unit_scale"] = scale

    m2 = type(m)(**{**m.__dict__, "xyz": xyz, "valid": None})
    tg, xyz, conf, near = _resample(m2, fps)
    xy = None if m.xy is None else m.xy[near]          # 2D image points: nearest source frame
    log["fps"] = fps
    log["gap_frames_filled"] = _fill_short_gaps(xyz, tg, max_gap_s)
    log["smooth_window_frames"] = _smooth(xyz, fps, smooth_s)

    if canonical:
        R, o, mode = body_frame(xyz)
        xyz = (xyz - o) @ R.T
        log["canonical"] = {"mode": mode, "up_in_source": R[1].round(3).tolist(), "origin": o.round(4).tolist()}

    valid = np.isfinite(xyz).all(-1)
    tracked = [k for k in range(xyz.shape[1]) if not (m.posture == "seated" and k in LOWER)]
    log["missing_ratio"] = float(1 - valid[:, tracked].mean())
    meta = {**m.meta, "post": log}
    return type(m)(xyz=xyz, t=tg, conf=conf, valid=valid, xy=xy, posture=m.posture, source=m.source,
                   origin=m.origin, tracked=tracked, music=m.music, chair=m.chair, labels=m.labels, meta=meta,
                   provenance=m.provenance)
