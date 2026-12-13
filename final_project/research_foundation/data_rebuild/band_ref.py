"""E-V36c: wrist-band reference for the self-filmed clips - a wrist position that does not come from any pose model.

    python band_ref.py --session ../../data/own_recordings/20261213_A --calibrate
    python band_ref.py --session ../../data/own_recordings/20261213_B --settings ../../data/own_recordings/20261213_A/bands/band_settings.json

For every clip recorded with bands (clips.csv, use=1; kinds probe / test / class / pair) and every frame: the centre of
the band on the LEFT wrist and of the band on the RIGHT wrist (the person's own left / right) in image pixels, or
'not visible'.  NO pose model is used anywhere in this file: only colour, size and continuity over time.

How (settings are learned on session A with --calibrate, written to band_settings.json, and then FROZEN: session B is
processed with --settings <that file>, see EXPERIMENTS E-V36c, rule 1):
  1. colour names come from the records (own_capture --left-band / --right-band) or from --left / --right;
     each name gives a wide hue range (the prior);
  2. background: pixels that have the band colour in more than half of the frames sampled over the whole session
     (a poster, a chair) are ignored;
  3. --calibrate: in the 'show the bands' steps (both wrists held side by side) the PAIR of one blob of each prior
     colour that lies closest together, has a similar size and strong colour is taken as the two bands; their hue /
     saturation / brightness percentiles become each band's own, narrower range, and their size the expected size;
  4. every frame: blobs of the band colour (not background, of a plausible size) -> the blob with the best
     size x continuity score; nothing suitable = not visible.  A competing blob far away = 'ambiguous' (kept, flagged);
  5. 'clutter' = how much else of the band colour moves in the picture, relative to the band itself.  Clothing of a
     band colour makes that band's reference unreliable: the tool says so instead of guessing.
What this reference is NOT: the wrist joint.  The band sits a few cm up the forearm, and a blurred or covered band is
'not visible'.  Scores made with it compare estimators with each other (EXPERIMENTS E-V36c, rules 6-7).

New files only, in <session>/bands[_<tag>]/ :
    <clip>_t<take>_bands.npz   xy (frames, 2, 2) px [left, right] NaN = not visible; area; flag (0 ok, 1 not visible,
                               2 ambiguous, 3 only a too-large blob); clutter; t (frame times of the clip record)
    band_settings.json         colour ranges and thresholds actually used (--calibrate: learned here)
    band_summary.json          per clip and per prompted step: visible share, jumps, left/right order check
    <clip>_t<take>_sheet.jpg   check sheet with the found centres (stays on this PC; --sheets 0 = none)
Existing outputs are never overwritten: a clip that already has its npz is skipped; use --tag for another attempt.
"""
import argparse, csv, json, sys, time
from pathlib import Path

import numpy as np

VERSION = "band_ref.py v1.1 (2026-12-13)"
# OpenCV hue 0..179.  Wide on purpose: --calibrate narrows it to the band that is actually worn.
HUE = {"red": [(0, 9), (170, 179)], "orange": [(6, 22)], "yellow": [(18, 36)], "green": [(36, 88)], "cyan": [(80, 102)],
       "blue": [(98, 130)], "purple": [(125, 152)], "pink": [(145, 172)]}
ALIAS = {"빨강": "red", "빨간": "red", "빨간색": "red", "주황": "orange", "주황색": "orange", "노랑": "yellow", "노란": "yellow", "노란색": "yellow",
         "초록": "green", "녹색": "green", "초록색": "green", "연두": "green", "하늘": "cyan", "하늘색": "cyan", "청록": "cyan",
         "파랑": "blue", "파란": "blue", "파란색": "blue", "남색": "blue", "보라": "purple", "보라색": "purple", "분홍": "pink", "분홍색": "pink", "핑크": "pink",
         "magenta": "pink", "violet": "purple", "lime": "green", "navy": "blue", "sky": "cyan", "skyblue": "cyan", "teal": "cyan"}
DEFAULT = dict(s_min=70, v_min=50, min_area=4e-5, max_area=0.02, bg_share=0.5, gate=0.10, open=3, close=7,
               ambiguous_ratio=0.6, ambiguous_dist=0.10, size_low=0.05, size_high=8.0, clutter_warn=1.0)
SKIN_LIKE = ("red", "orange", "pink", "yellow")
SIDES = ("left", "right")


def colour_key(name):
    n = str(name).strip().lower().replace(" ", "")
    n = ALIAS.get(n, n)
    if n not in HUE:
        raise SystemExit(f"band colour {name!r} is not usable. Use one of {sorted(HUE)} (white, black, grey and skin tones cannot be told apart by colour).")
    return n


def hue_mask(h, ranges):
    m = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        m |= (h >= lo) & (h <= hi)
    return m


def colour_mask(hsv, spec):
    return hue_mask(hsv[..., 0], spec["hue"]) & (hsv[..., 1] >= spec["s_min"]) & (hsv[..., 2] >= spec["v_min"])


def read_clips(session, kinds):
    """clips.csv rows with use=1, complete, bands worn, of the wanted kinds -> list of (record dict, video path)."""
    session = Path(session)
    rows = list(csv.DictReader(open(session / "clips.csv", newline="", encoding="utf-8-sig")))
    out = []
    for r in rows:
        if r.get("use") != "1" or r.get("status") != "complete" or r.get("kind") not in kinds or not r.get("file"):
            continue
        stem = Path(r["file"]).stem
        j, v = session / f"{stem}.json", session / r["file"]
        if not (j.is_file() and v.is_file()):
            print(f"   {stem}: record or video missing - left out"); continue
        rec = json.loads(j.read_text(encoding="utf-8"))
        if not rec.get("bands", {}).get("worn"):
            continue
        out.append((rec, v))
    return out


def show_steps(rec):
    return [(s["start"], s["end"]) for s in rec.get("steps", []) if s.get("label") == "show_bands" or "calib" in s.get("tags", [])]


def sample_frames(path, n, cv2, allowed=None):
    """n frames spread over the video (only frame numbers in 'allowed', if given), read in order (no seeking: some codecs
    seek badly) -> (index, BGR frame)."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    pool = np.arange(total) if allowed is None else np.asarray(allowed, int)
    pool = pool[pool < total]
    if not len(pool):
        pool = np.arange(total)
    want = set(pool[np.unique(np.linspace(0, len(pool) - 1, min(n, len(pool))).astype(int))].tolist())
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, f = cap.retrieve()
            if ok:
                yield i, f
        i += 1
    cap.release()


def background(clips, specs, per_clip, st, cv2):
    """Share of sampled frames in which a pixel has a band colour (wide prior) -> True where it is 'always there'.
    Frames of the 'show the bands' steps are left out: there the bands are held still on purpose."""
    acc, n = None, 0
    for rec, v in clips:
        t = np.asarray(rec.get("t", []), float)
        spans = show_steps(rec)
        allowed = np.flatnonzero(~np.any([(t >= a) & (t < b) for a, b in spans], 0)) if (len(t) and spans) else None
        for _, f in sample_frames(v, per_clip, cv2, allowed):
            hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
            m = np.stack([colour_mask(hsv, specs[s]) for s in SIDES]).astype(np.float32)
            acc = m if acc is None else acc + m
            n += 1
    if acc is None:
        raise SystemExit("no frames could be read")
    bg = acc / n > st["bg_share"]
    k = np.ones((7, 7), np.uint8)
    return np.stack([cv2.dilate(b.astype(np.uint8), k) > 0 for b in bg]), n


def blobs(mask, st, cv2, size_ref=None):
    """Connected blobs of a mask after opening / closing -> list of (area, cx, cy), largest first; plus 'only a too-large blob' flag.
    size_ref (share of the picture, learned band size): only blobs between size_low and size_high times that size count."""
    H, W = mask.shape
    m = mask.astype(np.uint8)
    if st["open"] > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((st["open"], st["open"]), np.uint8))
    if st["close"] > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((st["close"], st["close"]), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    lo, hi = st["min_area"] * W * H, st["max_area"] * W * H
    if size_ref:
        lo, hi = max(lo, st["size_low"] * size_ref * W * H), min(hi, st["size_high"] * size_ref * W * H)
    out, big = [], False
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a > hi:
            big = True
        elif a >= lo:
            out.append((a, float(cent[i, 0]), float(cent[i, 1])))
    out.sort(reverse=True)
    return out, big, (lab if n > 1 else None), stats, int(m.sum())


def calibrate(clips, prior, bg, st, cv2, per_step=40):
    """In the 'show the bands' steps the two bands are side by side: the pair (one blob per prior colour) that is
    closest together, of similar size and strongly coloured = the bands; their pixels give the narrow ranges."""
    pix = {s: [] for s in SIDES}; areas = {s: [] for s in SIDES}; too_big = {s: 0 for s in SIDES}
    ratio = []; kept = []; order = []
    seen = used = 0
    for rec, v in clips:
        spans = show_steps(rec)
        if not spans:
            continue
        t = np.asarray(rec["t"], float)
        idx = np.flatnonzero(np.any([(t >= a) & (t < b) for a, b in spans], 0))
        if not len(idx):
            continue
        idx = set(idx[np.unique(np.linspace(0, len(idx) - 1, min(per_step, len(idx))).astype(int))].tolist())
        cap = cv2.VideoCapture(str(v)); i = 0
        while i <= max(idx):
            ok, f = cap.read()
            if not ok:
                break
            if i in idx:
                seen += 1
                hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
                H, W = hsv.shape[:2]; diag = float(np.hypot(W, H))
                if len(kept) < 120:
                    kept.append(hsv)
                cands = []
                for k, s in enumerate(SIDES):
                    m = colour_mask(hsv, prior[s]) & ~bg[k]
                    bl, big, lab, stats, total = blobs(m, st, cv2)
                    too_big[s] += int(big)
                    row = []
                    for a_, cx, cy in bl[:6]:
                        j = int(lab[int(round(cy)), int(round(cx))])
                        if j == 0:                               # centre outside the blob (ring shape): find the blob by its area
                            j = 1 + int(np.argmin(np.abs(stats[1:, cv2.CC_STAT_AREA] - a_)))
                        sel = (lab == j) & m
                        core = cv2.erode(sel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0     # without the blended edge pixels
                        if core.sum() >= 12:
                            sel = core
                        if sel.sum() >= 8:
                            row.append((a_, cx, cy, sel, float(np.median(hsv[..., 1][sel])), total))
                    cands.append(row)
                best = None
                for L in cands[0]:
                    for R in cands[1]:
                        d = np.hypot(L[1] - R[1], L[2] - R[2]) / diag
                        if d > 0.35 or not (1 / 6 <= L[0] / R[0] <= 6):       # two bands side by side are close and of similar size
                            continue
                        sc = -d - 0.3 * abs(np.log(L[0] / R[0])) + 0.5 * (L[4] + R[4]) / 255
                        if best is None or sc > best[0]:
                            best = (sc, L, R)
                if best is not None:
                    used += 1
                    ratio.append(best[1][0] / best[2][0])
                    order.append(best[1][1] > best[2][1])            # facing the camera, the person's LEFT wrist is on the image right
                    for s, B_ in zip(SIDES, best[1:]):
                        pix[s].append(hsv[B_[3]]); areas[s].append(B_[0] / (W * H))
            i += 1
        cap.release()
    spec, note = {}, {}
    for s in SIDES:
        p = dict(prior[s])
        if used >= 5:
            px = np.concatenate(pix[s]).astype(int)
            h = px[:, 0]
            wrap = len(prior[s]["hue"]) > 1                      # red: work on the hue turned by half a circle
            hh = (h + 90) % 180 if wrap else h
            lo, hi = np.percentile(hh, [2, 98])
            lo, hi = int(max(0, np.floor(lo) - 4)), int(min(179, np.ceil(hi) + 4))
            if wrap:
                a, b = (lo - 90) % 180, (hi - 90) % 180
                p["hue"] = [(a, b)] if a <= b else [(0, b), (a, 179)]
            else:
                p["hue"] = [(lo, hi)]
            p["s_min"] = int(max(40, np.percentile(px[:, 1], 5) - 25))
            p["v_min"] = int(max(35, np.percentile(px[:, 2], 5) - 35))
            p["size_ref"] = float(np.median(areas[s]))
            note[s] = dict(frames=used, pixels=int(len(px)), hue_median=float(np.median(h)), s_median=float(np.median(px[:, 1])),
                           v_median=float(np.median(px[:, 2])), size_left_over_right=round(float(np.median(ratio)), 2),
                           left_on_image_right=round(float(np.mean(order)), 3),
                           source="learned from the 'show the bands' steps")
        else:
            p["size_ref"] = None
            note[s] = dict(frames=used, source="NOT learned (the two bands were not found side by side in the 'show the bands' steps): the wide prior range is used")
        note[s]["frames_with_a_too_large_blob"] = too_big[s]
        spec[s] = p
    for k, s in enumerate(SIDES):                                # second look at the same frames, now with the learned range and size
        if spec[s].get("size_ref"):
            found, cl = 0, []
            for hsv in kept:
                bl, _, _, _, total = blobs(colour_mask(hsv, spec[s]) & ~bg[k], st, cv2, spec[s]["size_ref"])
                if bl:
                    found += 1; cl.append((total - bl[0][0]) / max(bl[0][0], 1))
            note[s]["found_with_learned_range"] = round(found / max(len(kept), 1), 3)
            note[s]["clutter_median"] = round(float(np.median(cl)), 2) if cl else None
    return spec, note, seen


def advice(side, name, cal, seen, st):
    """Warnings about one band after calibration -> list of (code, text).  Also used by the capture tool right after the camera check."""
    out = []
    if "NOT learned" in cal["source"]:
        return [("not_found", f"the {side} band ({name}) was not found next to the other band while the bands were shown. Wrong colour name, band out of view, or too dark?")]
    if cal.get("frames", 0) < 0.5 * max(seen, 1):
        out.append(("few_frames", f"the two bands were found side by side in only {cal['frames']} of {seen} 'show the bands' frames."))
    if cal.get("found_with_learned_range", 1.0) < 0.8:
        out.append(("low_found", f"with the learned colour the {side} band is seen in only {cal['found_with_learned_range'] * 100:.0f} % of the 'show the bands' frames."))
    if (cal.get("clutter_median") or 0) > st["clutter_warn"]:
        out.append(("clutter", f"much else in the picture has the {name} band colour (clothing?): {cal['clutter_median']:.1f} times the band's own area. "
                               f"The {side} band cannot be followed reliably - change the top or the band colour."))
    if cal.get("frames_with_a_too_large_blob", 0) > 0.3 * max(seen, 1):
        out.append(("too_large", f"a large area has the {name} band colour (clothing or a big object). The {side} band is lost whenever it is in front of it."))
    r = cal.get("size_left_over_right", 1.0)
    if not (1 / 3 <= r <= 3):
        out.append(("size_ratio", f"the two bands look very different in size (left / right = {r:.1f}): one of them may be something else of that colour."))
    if name in SKIN_LIKE and cal.get("s_median", 255) < 150:
        out.append(("skin_like", f"the {name} band is not much more saturated than skin (saturation {cal['s_median']:.0f}); green, blue, cyan or purple bands are safer."))
    if side == "left" and cal.get("left_on_image_right", 1.0) < 0.5:
        out.append(("order", "while the bands were shown, the LEFT band was on the image LEFT. Facing the camera, your own left wrist is on the RIGHT of the saved picture "
                             "(the preview is mirrored): are the two colours given the other way round?"))
    return out


def quick_check(rec, video, left="", right="", cv2=None):
    """Right after the camera check clip: can the two bands be told apart from everything else?
    -> (ok or None, [dict(side, code, text)], details).  No pose model."""
    if cv2 is None:
        import cv2
    st = dict(DEFAULT)
    names = {}
    for s, given in zip(SIDES, (left or rec.get("bands", {}).get("left", ""), right or rec.get("bands", {}).get("right", ""))):
        if not given or given == "not given":
            return None, [dict(side="", code="no_colours", text="band colours were not given (-LeftBand / -RightBand): no band check")], {}
        names[s] = colour_key(given)
    if names["left"] == names["right"]:
        return False, [dict(side="", code="same_colour", text="both bands have the same colour: left and right cannot be told apart")], {}
    prior = {s: dict(name=names[s], hue=HUE[names[s]], s_min=st["s_min"], v_min=st["v_min"]) for s in SIDES}
    bg, _ = background([(rec, video)], prior, 40, st, cv2)
    spec, cal, seen = calibrate([(rec, video)], prior, bg, st, cv2)
    items = [dict(side=s, code=c, text=t) for s in SIDES for c, t in advice(s, names[s], cal[s], seen, st)]
    hl, hr = (hue_mask(np.arange(180), spec[s]["hue"]) for s in SIDES)
    if (hl & hr).any():
        items.append(dict(side="", code="too_close", text="the two band colours are too close to each other: use two clearly different colours"))
    det = {s: dict(colour=names[s], hue=[list(r) for r in spec[s]["hue"]], saturation=cal[s].get("s_median"), frames=cal[s].get("frames"), of=seen) for s in SIDES}
    return not items, items, det


def track_clip(rec, v, spec, bg, st, cv2, sheets=0):
    """Every frame of one clip -> xy (N,2,2), area (N,2), flag (N,2) and, if wanted, a check sheet."""
    cap = cv2.VideoCapture(str(v))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    diag = float(np.hypot(W, H))
    N = int(rec.get("frames") or len(rec["t"]))
    xy = np.full((N, 2, 2), np.nan, np.float32); area = np.zeros((N, 2), np.float32); flag = np.ones((N, 2), np.uint8)
    clutter = np.full((N, 2), np.nan, np.float32)
    last = [None, None]; lost = [99, 99]; vel = [np.zeros(2), np.zeros(2)]
    keep = set(np.unique(np.linspace(0, N - 1, sheets).astype(int)).tolist()) if sheets else set()
    thumbs = []
    i = 0
    while i < N:
        ok, f = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        for k, s in enumerate(SIDES):
            bl, big, _, _, total = blobs(colour_mask(hsv, spec[s]) & ~bg[k], st, cv2, spec[s].get("size_ref"))
            if not bl:
                flag[i, k] = 3 if big else 1
                lost[k] += 1
                continue
            if last[k] is not None and lost[k] <= 15:
                pred = last[k] + vel[k] * min(lost[k] + 1, 3)
                g = st["gate"] * diag * (1 + 0.5 * lost[k])
                sc = [a / (1.0 + ((cx - pred[0]) ** 2 + (cy - pred[1]) ** 2) / g ** 2) for a, cx, cy in bl]
            else:
                sc = [float(a) for a, _, _ in bl]
            o = np.argsort(sc)[::-1]
            a, cx, cy = bl[o[0]]
            amb = len(o) > 1 and sc[o[1]] >= st["ambiguous_ratio"] * sc[o[0]] and np.hypot(bl[o[1]][1] - cx, bl[o[1]][2] - cy) > st["ambiguous_dist"] * diag
            p = np.array([cx, cy])
            vel[k] = (p - last[k]) if (last[k] is not None and lost[k] == 0) else np.zeros(2)
            last[k], lost[k] = p, 0
            xy[i, k], area[i, k], flag[i, k] = p, a, 2 if amb else 0
            clutter[i, k] = (total - a) / max(a, 1)
        if i in keep:
            g = f.copy()
            for k, col in ((0, (255, 255, 255)), (1, (0, 0, 0))):
                if np.isfinite(xy[i, k]).all():
                    c = (int(xy[i, k, 0]), int(xy[i, k, 1]))
                    cv2.circle(g, c, max(6, W // 90), col, 2, cv2.LINE_AA)
                    cv2.putText(g, "LR"[k], (c[0] + 8, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, W / 1100), col, 2, cv2.LINE_AA)
            tw = 320
            g = cv2.resize(g, (tw, int(round(H * tw / W))), interpolation=cv2.INTER_AREA)
            cv2.putText(g, f"{i}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            thumbs.append(g)
        i += 1
    cap.release()
    sheet = None
    if thumbs:
        cols = 6
        while len(thumbs) % cols:
            thumbs.append(np.zeros_like(thumbs[0]))
        sheet = np.vstack([np.hstack(thumbs[r:r + cols]) for r in range(0, len(thumbs), cols)])
    return dict(xy=xy, area=area, flag=flag, clutter=clutter, read=i, size=(W, H), size_ref=[spec[s].get("size_ref") for s in SIDES]), sheet


def summarise(rec, d):
    """Model-free checks of one clip: visible share per prompted step, jumps, left/right order while facing the camera."""
    N = d["read"]; xy, flag = d["xy"][:N], d["flag"][:N]
    W, H = d["size"]; diag = float(np.hypot(W, H))
    t = np.asarray(rec["t"], float)[:N]
    vis = flag != 1
    vis &= flag != 3
    cl = d["clutter"][:N]
    out = {"frames": int(N), "frames_in_record": int(len(rec["t"])), "visible": [round(float(vis[:, k].mean()), 4) for k in (0, 1)],
           "clutter_median": [round(float(np.nanmedian(cl[:, k])), 2) if np.isfinite(cl[:, k]).any() else None for k in (0, 1)],
           "larger_than_3x_band_size": [None if not d.get("size_ref", (None, None))[k] else
                                        round(float((d["area"][:N][vis[:, k], k] > 3 * d["size_ref"][k] * W * H).mean()) if vis[:, k].any() else 0.0, 3) for k in (0, 1)],
           "ambiguous": [round(float((flag[:, k] == 2).mean()), 4) for k in (0, 1)],
           "only_too_large_blob": [round(float((flag[:, k] == 3).mean()), 4) for k in (0, 1)], "steps": []}
    jumps = []
    for k in (0, 1):
        p = xy[:, k]; ok = np.isfinite(p).all(-1)
        both = ok[1:] & ok[:-1]
        step = np.linalg.norm(p[1:] - p[:-1], axis=-1)
        jumps.append(int((step[both] > 0.2 * diag).sum()))
    out["jumps_over_0.2_diagonal"] = jumps
    order = []
    for s in rec.get("steps", []):
        m = (t >= s["start"]) & (t < s["end"])
        if not m.any():
            continue
        row = {"label": s["label"], "tags": s.get("tags", []), "frames": int(m.sum()),
               "visible": [round(float(vis[m, k].mean()), 3) for k in (0, 1)]}
        out["steps"].append(row)
        if "neutral" in s.get("tags", []) or s["label"] == "show_bands":
            b = m & np.isfinite(xy).all((1, 2))
            if b.sum() >= 5:
                order.append(float((xy[b, 0, 0] > xy[b, 1, 0]).mean()))      # facing the camera: the person's LEFT wrist is on the image right
    out["left_band_on_image_right_while_facing_camera"] = round(float(np.mean(order)), 3) if order else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="folder written by own_capture.py (clips.csv, *.mp4, *.json)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--calibrate", action="store_true", help="development session (A): learn the band colours here and save the settings")
    g.add_argument("--settings", help="band_settings.json of the development session: used as it is (evaluation session B)")
    ap.add_argument("--kinds", nargs="+", default=["check", "probe", "test", "class", "pair"])
    ap.add_argument("--left", default="", help="colour of the LEFT-wrist band if the records do not have it")
    ap.add_argument("--right", default="")
    ap.add_argument("--tag", default="", help="write to <session>/bands_<tag> (another attempt; nothing is overwritten)")
    ap.add_argument("--sheets", type=int, default=24, help="frames on the check sheet of each clip (0 = none)")
    ap.add_argument("--bg-frames", type=int, default=40, help="frames per clip sampled for the background")
    ap.add_argument("--allow-prior", action="store_true", help="--calibrate: go on with the wide colour ranges when the bands could not be learned (flagged)")
    for k, v in DEFAULT.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=None, help=f"default {v}")
    a = ap.parse_args()
    import cv2
    t0 = time.time()
    session = Path(a.session)
    if not (session / "clips.csv").is_file():
        raise SystemExit(f"no clips.csv in {session}")
    out = session / ("bands" + (f"_{a.tag}" if a.tag else ""))
    clips = read_clips(session, a.kinds)
    if not clips:
        raise SystemExit("no complete clip with bands (use=1) in this session")
    if a.settings:
        S = json.loads(Path(a.settings).read_text(encoding="utf-8"))
        st, spec = S["thresholds"], {s: dict(S["bands"][s], hue=[tuple(r) for r in S["bands"][s]["hue"]]) for s in SIDES}
        names = {s: S["bands"][s]["name"] for s in SIDES}
        changed = [k for k in DEFAULT if getattr(a, k) is not None]
        if changed:
            raise SystemExit(f"--settings means frozen settings; remove {['--' + k.replace('_', '-') for k in changed]}")
        for rec, _ in clips:
            for s in SIDES:
                given = rec["bands"].get(s, "")
                if given and given != "not given" and colour_key(given) != names[s]:
                    raise SystemExit(f"{rec['clip']}: the {s} band is recorded as {given!r} but the settings were learned for {names[s]!r}. "
                                     "If the bands were swapped or changed, the settings of session A do not apply.")
    else:
        st = {k: (getattr(a, k) if getattr(a, k) is not None else v) for k, v in DEFAULT.items()}
        names = {}
        for s in SIDES:
            given = getattr(a, s) or next((rec["bands"].get(s, "") for rec, _ in clips if rec["bands"].get(s, "") not in ("", "not given")), "")
            if not given:
                raise SystemExit(f"the colour of the {s} band is not in the records; give --{s} <colour>  (one of {sorted(HUE)})")
            names[s] = colour_key(given)
        if names["left"] == names["right"]:
            raise SystemExit("both bands have the same colour: left and right cannot be told apart")
        spec = {s: dict(name=names[s], hue=HUE[names[s]], s_min=st["s_min"], v_min=st["v_min"]) for s in SIDES}
    print(f"{VERSION}   session {session.name}: {len(clips)} clip(s) with bands; left = {names['left']}, right = {names['right']}", flush=True)
    wide = {s: dict(name=names[s], hue=HUE[names[s]], s_min=min(st["s_min"], spec[s]["s_min"]), v_min=min(st["v_min"], spec[s]["v_min"])) for s in SIDES}
    bg, nbg = background(clips, wide, a.bg_frames, st, cv2)
    print(f"background: {nbg} frames sampled; always-there share of the picture: left colour {bg[0].mean() * 100:.2f} %, right colour {bg[1].mean() * 100:.2f} %  [{time.time() - t0:.0f} s]", flush=True)
    cal, cal_warn = None, []
    if a.calibrate:
        spec, cal, seen = calibrate(clips, spec, bg, st, cv2)
        for s in SIDES:
            spec[s]["name"] = names[s]
            print(f"   {s:5s} band ({names[s]}): hue {spec[s]['hue']}  saturation >= {spec[s]['s_min']}  brightness >= {spec[s]['v_min']}   {cal[s]['source']} ({cal[s]['frames']} of {seen} frames)", flush=True)
            for code, line in advice(s, names[s], cal[s], seen, st):
                print("   WARNING: " + line)
                cal_warn.append(dict(side=s, code=code, text=line))
        hl, hr = (hue_mask(np.arange(180), spec[s]["hue"]) for s in SIDES)
        if (hl & hr).any():
            raise SystemExit("STOP: the two learned colour ranges overlap; left and right cannot be told apart. Use two clearly different colours.")
        if any("NOT learned" in cal[s]["source"] for s in SIDES) and not a.allow_prior:
            raise SystemExit("STOP: the bands could not be learned from the 'show the bands' steps (see above), so there is no trustworthy reference.\n"
                             "      Nothing was written. Possible causes: a colour name that does not fit, clothing in a band colour, bands not shown.\n"
                             "      --allow-prior goes on with the wide colour ranges anyway (the result is then flagged as not calibrated).")
    out.mkdir(parents=True, exist_ok=True)
    f_set = out / "band_settings.json"
    settings = dict(tool=VERSION, bands={s: dict(spec[s], hue=[list(r) for r in spec[s]["hue"]]) for s in SIDES}, thresholds=st,
                    learned_on=(dict(session=session.name, clips=[rec["clip"] for rec, _ in clips], calibration=cal, warnings=cal_warn,
                                     at=time.strftime("%Y-%m-%dT%H:%M:%S")) if a.calibrate else None),
                    frozen_from=None if a.calibrate else str(a.settings),
                    note="no pose model is used; the background mask is recomputed per session by the same rule")
    if not f_set.exists():
        f_set.write_text(json.dumps(settings, indent=1, ensure_ascii=False), encoding="utf-8")
    elif json.loads(f_set.read_text(encoding="utf-8"))["bands"] != settings["bands"]:
        raise SystemExit(f"STOP: {f_set} exists with other colour ranges. Use --tag <name> for another attempt (nothing is overwritten).")
    summary = {"tool": VERSION, "session": session.name, "settings": str(f_set), "clips": {}}
    f_sum = out / "band_summary.json"
    if f_sum.exists():
        summary["clips"] = json.loads(f_sum.read_text(encoding="utf-8")).get("clips", {})
    for rec, v in clips:
        stem = Path(rec["file"]).stem
        f_npz = out / f"{stem}_bands.npz"
        if f_npz.exists():
            print(f"   exists, skip {f_npz.name}"); continue
        t1 = time.time()
        d, sheet = track_clip(rec, v, spec, bg, st, cv2, a.sheets)
        N = d["read"]
        tt = np.asarray(rec["t"], float)
        np.savez_compressed(f_npz, xy=d["xy"][:N], area=d["area"][:N], flag=d["flag"][:N], clutter=d["clutter"][:N], t=tt[:N], size=np.array(d["size"]),
                            sides=np.array(SIDES), colours=np.array([names[s] for s in SIDES]), writer_fps=float(rec.get("writer_fps") or 0))
        if sheet is not None:
            cv2.imwrite(str(out / f"{stem}_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        sm = summarise(rec, d)
        sm.update(kind=rec["kind"], posture=rec.get("posture"), seconds=round(time.time() - t1, 1))
        summary["clips"][stem] = sm
        o = sm["left_band_on_image_right_while_facing_camera"]
        print(f"   {stem}: {N} frames, visible L {sm['visible'][0] * 100:.1f} % R {sm['visible'][1] * 100:.1f} %, ambiguous L {sm['ambiguous'][0] * 100:.1f} % R {sm['ambiguous'][1] * 100:.1f} %, "
              f"jumps {sm['jumps_over_0.2_diagonal']}, left band on the image right while facing the camera: {'n/a' if o is None else f'{o * 100:.0f} %'}  [{sm['seconds']} s]", flush=True)
        if N != len(tt):
            print(f"      note: the video has {N} readable frames, the record lists {len(tt)}")
        warn = []
        if o is not None and o < 0.5:
            warn.append(dict(side="", code="order", text="while facing the camera the LEFT band is mostly on the image LEFT - are the two colours the other way round?"))
        for k, sd in enumerate(SIDES):
            big3 = sm["larger_than_3x_band_size"][k]
            if big3 is not None and big3 > 0.1:
                warn.append(dict(side=sd, code="oversized", text=f"in {big3 * 100:.0f} % of the frames the {sd} 'band' is more than 3 times the size it had when it was shown: "
                                 f"something else of the {names[sd]} colour is probably being followed. The {sd} band reference of this clip is NOT reliable."))
            c = sm["clutter_median"][k]
            if c is not None and c > st["clutter_warn"]:
                warn.append(dict(side=sd, code="clutter", text=f"other things of the {names[sd]} band colour move in the picture (clothing?): {c:.1f} times the band's own area. "
                                 f"The {sd} band reference of this clip is NOT reliable."))
            if sm["ambiguous"][k] > 0.05:
                warn.append(dict(side=sd, code="ambiguous", text=f"in {sm['ambiguous'][k] * 100:.0f} % of the frames a second blob of the {names[sd]} colour competed with the {sd} band."))
        for w in warn:
            print("      WARNING: " + w["text"])
        sm["warnings"] = warn
        f_sum.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written: {out}   ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
