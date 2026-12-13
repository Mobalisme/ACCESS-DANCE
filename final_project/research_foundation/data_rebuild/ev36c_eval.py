"""E-V36c: self-filmed clips with wrist bands - run the estimators on the recorded frames and score the WRISTS against the bands.

    python ev36c_eval.py --session ../../data/own_recordings/20261213_A --run ^
        --models orig=work/opstudy_20261211_v15/ckpt/FD_seed417/final.pt A=work/ev38/ckpt/A/final.pt adapt=work/ev35_adapt/ckpt/FD_seed417_adapt/final.pt

1. --run: every clip (kinds --kinds, default probe; clips.csv use=1) is played through the live engine once per model
   (motion_core.live, --hpm-select track, every frame, keypoints only: --no-save-video).  New folders only:
   data/live_sessions/own_<session>/<model>/<clip>/ ; a clip that already has a session there is skipped.
2. scoring against <session>/<--bands>/<clip>_bands.npz (band_ref.py: band centres found by colour, no pose model).
   Rules fixed before the filming (EXPERIMENTS E-V36c, 2026-12-13 08:45):
     unit B = longer side of the person box given to HPM (box around the MediaPipe joints with confidence >= 0.5, + 8 %);
     side      both bands visible and more than 0.12 B apart: the estimated wrist is nearer to its own band than to the other;
     gross     more than 0.2 B from its own band;   close: within 0.1 B;
     collapse  bands more than 0.12 B apart but the two estimated wrists within 0.05 B;
     contact   bands within 0.10 B -> the two estimated wrists within 0.15 B (kept);
     by the prompted step tags (raised, one_arm, two_arms, contact, cross, occlusion, fast, side_view, back_view, turn, neutral).
   Frames in which a band is not visible are not scored for position; their share is reported, and what each estimator
   does there (output present, how much it moves) is listed separately.
   The band sits a few cm up the forearm, not on the wrist joint: the same offset applies to every estimator, so read the
   numbers as a comparison between estimators.  One person, one room: not the UTD numbers, not comparable with them.
   MediaPipe is the yardstick.  A model named 'adapt' was fine-tuned on MediaPipe output (E-V35): it is labelled as a
   MediaPipe-distilled model and is not an independent result.
Output: <out>/<session>/ev36c_scores.json (+ the table on the console).  No image leaves this PC; nothing existing is changed.
"""
import argparse, csv, json, subprocess, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MP8 = list(range(5, 13))                                   # the 8 shared joints in the COCO-17 order of motion_raw
LW, RW = 4, 5
TAGS = ["neutral", "raised", "one_arm", "two_arms", "contact", "cross", "occlusion", "fast", "side_view", "back_view", "turn"]
RULE = dict(apart=0.12, gross=0.2, close=0.1, collapse=0.05, contact_ref=0.10, contact_est=0.15, min_conf=0.5, box_margin=0.08)


def pairs(items):
    out = {}
    for it in items:
        k, _, v = it.partition("=")
        if not v:
            raise SystemExit(f"expected name=path, got {it!r}")
        out[k] = v
    return out


def clips_of(session, kinds):
    rows = list(csv.DictReader(open(session / "clips.csv", newline="", encoding="utf-8-sig")))
    out = []
    for r in rows:
        if r.get("use") == "1" and r.get("status") == "complete" and r.get("kind") in kinds and r.get("file"):
            stem = Path(r["file"]).stem
            if (session / f"{stem}.json").is_file() and (session / r["file"]).is_file():
                out.append((stem, json.loads((session / f"{stem}.json").read_text(encoding="utf-8")), session / r["file"]))
    return out


def session_of(folder):
    s = [d for d in folder.iterdir() if d.is_dir() and (d / "session.json").is_file()] if folder.is_dir() else []
    return sorted(s)[-1] if s else None


def kind_of(ck, given=""):
    arch = Path(ck).parent / "arch.json"
    return given or (json.loads(arch.read_text(encoding="utf-8")).get("kind", "FD") if arch.is_file() else "FD")


def run_one(a, clip, video, posture, ck, folder):
    cmd = [sys.executable, "-m", "motion_core.live", "--source", str(video), "--model", str(a.model),
           "--hpm-ckpt", str(Path(ck).resolve()), "--hpm-kind", kind_of(ck), "--hpm-device", a.hpm_device, "--hpm-select", "track",
           "--posture", "seated" if posture in ("seated", "desk") else "standing", "--record", "--no-window", "--no-save-video", "--out", str(folder),
           "--source-type", "own_recording", "--rights", "self-filmed", "--consent", "yes", "--allowed-use", "research"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [l for l in (r.stdout + r.stderr).splitlines() if l and not l.startswith(("W0000", "INFO", "WARNING"))][-3:]
    return r.returncode, round(time.time() - t0, 1), tail


def box_side(px, valid, margin):
    p = px[valid]
    if len(p) < 2:
        return np.nan
    wh = np.maximum(p.max(0) - p.min(0), 1.0) * (1 + 2 * margin)
    return float(wh.max())


def load_clip(stem, rec, bands_dir, sessions):
    """-> dict of per-frame arrays for one clip: bands, unit B, tags and the wrists of every estimator (NaN = no output)."""
    b = np.load(bands_dir / f"{stem}_bands.npz")
    N = len(b["xy"]); W, H = (int(x) for x in b["size"])
    fps = float(rec.get("writer_fps") or 30.0)
    band = b["xy"].astype(float); vis = (b["flag"] == 0) | (b["flag"] == 2)
    band[~vis] = np.nan
    t = np.asarray(rec["t"], float)[:N]
    tags = {g: np.zeros(N, bool) for g in TAGS}
    for s in rec.get("steps", []):
        m = (t >= s["start"]) & (t < s["end"])
        for g in s.get("tags", []):
            if g in tags:
                tags[g] |= m
    est, Bu, mp_done, info = {}, None, False, {}
    for name, sd in sessions.items():
        m = np.load(sd / "motion_raw.adm.npz")
        n = min(N, len(m["t"]))
        if not mp_done:                                         # MediaPipe and the unit come from the first model's session
            idx = np.rint(m["t"] * fps).astype(int); ok = (idx >= 0) & (idx < N)
            px = np.full((N, 17, 2), np.nan); cf = np.zeros((N, 17))
            px[idx[ok]] = m["xy"][ok].astype(float) * [W, H]; cf[idx[ok]] = m["conf"][ok]
            val = np.isfinite(px).all(-1) & (cf >= RULE["min_conf"])
            Bu = np.array([box_side(px[i], val[i], RULE["box_margin"]) for i in range(N)])
            w = px[:, MP8][:, [LW, RW]].copy(); w[~val[:, MP8][:, [LW, RW]]] = np.nan
            est["MediaPipe"] = w; mp_done = True
            info["frames_in_session"] = int(len(m["t"])); info["frames_in_clip"] = int(N); info["time_span_s"] = [round(float(m["t"][0]), 3), round(float(m["t"][n - 1]), 3)]
        hp = sd / "hpm_pose.npz"
        w = np.full((N, 2, 2), np.nan)
        if hp.is_file():
            h = np.load(hp)
            idx = np.rint(h["t"] * fps).astype(int); ok = (idx >= 0) & (idx < N)
            w[idx[ok]] = h["xy"][ok][:, [LW, RW]].astype(float) * [W, H]
        est[name] = w
    return dict(band=band, B=Bu, tags=tags, est=est, N=N, info=info)


def score(D, mask=None):
    """Numbers of every estimator over the frames in mask (all clips pooled)."""
    band, B = D["band"], D["B"]
    M = np.ones(len(B), bool) if mask is None else mask
    okB = np.isfinite(B) & M
    bv = np.isfinite(band).all(-1)                               # (N, 2) band visible
    both = bv.all(1) & okB
    sep = np.linalg.norm(band[:, 0] - band[:, 1], axis=-1) / B
    apart, touching = both & (sep > RULE["apart"]), both & (sep < RULE["contact_ref"])
    out = {"frames": int(M.sum()), "frames_with_person_box": int(okB.sum()),
           "band_visible": [round(float(bv[M, k].mean()), 4) if M.any() else None for k in (0, 1)],
           "frames_bands_apart": int(apart.sum()), "frames_bands_touching": int(touching.sum()), "estimators": {}}
    for name, w in D["est"].items():
        has = np.isfinite(w).all(-1)                             # (N, 2) estimator gives this wrist
        r = {}
        d_own = np.stack([np.linalg.norm(w[:, k] - band[:, k], axis=-1) for k in (0, 1)], 1) / B[:, None]
        d_oth = np.stack([np.linalg.norm(w[:, k] - band[:, 1 - k], axis=-1) for k in (0, 1)], 1) / B[:, None]
        side, gross, close, gross_c, cover = [], [], [], [], []
        for k in (0, 1):
            m = apart & has[:, k]
            side.append(float((d_own[m, k] < d_oth[m, k]).mean()) if m.any() else None)
            ref = bv[:, k] & okB                                 # frames in which this wrist can be scored
            m = ref & has[:, k]
            gross.append(float((d_own[m, k] > RULE["gross"]).mean()) if m.any() else None)
            close.append(float((d_own[m, k] <= RULE["close"]).mean()) if m.any() else None)
            gross_c.append(float(((d_own[ref, k] > RULE["gross"]) | ~has[ref, k]).mean()) if ref.any() else None)   # no output counts as wrong
            cover.append(float(has[ref, k].mean()) if ref.any() else None)
        ww = np.linalg.norm(w[:, 0] - w[:, 1], axis=-1) / B
        m = apart & has.all(1)
        r["collapse"] = float((ww[m] < RULE["collapse"]).mean()) if m.any() else None
        m = touching & has.all(1)
        r["contact_kept"] = float((ww[m] < RULE["contact_est"]).mean()) if m.any() else None
        r["contact_frames"] = int(m.sum())
        hid = ~bv & okB[:, None] & M[:, None]                    # band hidden: what does the estimator do?
        mv = np.linalg.norm(np.diff(w, axis=0), axis=-1) / B[1:, None]
        r["band_hidden"] = {"frames": [int(hid[:, k].sum()) for k in (0, 1)],
                            "output_present": [round(float(has[hid[:, k], k].mean()), 3) if hid[:, k].any() else None for k in (0, 1)],
                            "median_step_B": [round(float(np.nanmedian(mv[hid[1:, k], k])), 4) if hid[1:, k].any() and np.isfinite(mv[hid[1:, k], k]).any() else None for k in (0, 1)]}
        r.update(side=side, gross=gross, close=close, gross_missing_counted=gross_c, coverage=cover,
                 n_side=[int((apart & has[:, k]).sum()) for k in (0, 1)], n_position=[int((bv[:, k] & okB & has[:, k]).sum()) for k in (0, 1)])
        out["estimators"][name] = r
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="folder written by own_capture.py")
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint (final.pt; the kind is read from arch.json next to it, else FD)")
    ap.add_argument("--kinds", nargs="+", default=["probe"])
    ap.add_argument("--bands", default="bands", help="sub-folder of the session with the band references (band_ref.py)")
    ap.add_argument("--run", action="store_true", help="play the clips through the live engine first (skips what is already there)")
    ap.add_argument("--model", default=str(HERE / "pose_landmarker_full.task"))
    ap.add_argument("--hpm-device", default="cuda")
    ap.add_argument("--live-out", default="", help="default: data/live_sessions/own_<session>")
    ap.add_argument("--out", default=str(HERE / "work" / "ev36c"))
    a = ap.parse_args()
    session = Path(a.session).resolve()
    models = pairs(a.models)
    if "MediaPipe" in models:
        raise SystemExit("'MediaPipe' is the yardstick; give the model another name")
    clips = clips_of(session, a.kinds)
    if not clips:
        raise SystemExit(f"no complete clip of kinds {a.kinds} with use=1 in {session}")
    live = Path(a.live_out) if a.live_out else ROOT / "data" / "live_sessions" / f"own_{session.name}"
    if a.run:
        for f in [a.model] + list(models.values()):
            if not Path(f).is_file():
                raise SystemExit(f"missing {f}")
        todo = [(n, stem) for n in models for stem, _, _ in clips if session_of(live / n / stem) is None]
        print(f"{len(clips)} clip(s) x {len(models)} model(s): {len(todo)} run(s) to do  -> {live}", flush=True)
        for name, ck in models.items():
            for stem, rec, video in clips:
                folder = live / name / stem
                if session_of(folder) is not None:
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                rc, sec, tail = run_one(a, stem, video, rec.get("posture", "standing"), ck, folder)
                print(f"   {name} {stem}: rc={rc} {sec}s " + (tail[-1][:160] if tail else ""), flush=True)
                if rc != 0:
                    for l in tail:
                        print("      " + l[:300])
    bands_dir = session / a.bands
    if not bands_dir.is_dir():
        raise SystemExit(f"no band reference in {bands_dir}: run band_ref.py first")
    settings = json.loads((bands_dir / "band_settings.json").read_text(encoding="utf-8")) if (bands_dir / "band_settings.json").is_file() else {}
    summary = json.loads((bands_dir / "band_summary.json").read_text(encoding="utf-8")).get("clips", {}) if (bands_dir / "band_summary.json").is_file() else {}
    per_clip, pooled, used, left_out = {}, None, [], []
    for stem, rec, _ in clips:
        if not (bands_dir / f"{stem}_bands.npz").is_file():
            left_out.append((stem, "no band reference")); continue
        sess = {n: session_of(live / n / stem) for n in models}
        missing = [n for n, s in sess.items() if s is None]
        if missing:
            left_out.append((stem, f"no session for {missing}")); continue
        D = load_clip(stem, rec, bands_dir, sess)
        per_clip[stem] = dict(score(D), info=D["info"], posture=rec.get("posture"), kind=rec.get("kind"))
        used.append(stem)
        if pooled is None:
            pooled = {"band": D["band"], "B": D["B"], "tags": D["tags"], "est": D["est"]}
        else:
            pooled = {"band": np.concatenate([pooled["band"], D["band"]]), "B": np.concatenate([pooled["B"], D["B"]]),
                      "tags": {g: np.concatenate([pooled["tags"][g], D["tags"][g]]) for g in TAGS},
                      "est": {n: np.concatenate([pooled["est"][n], D["est"][n]]) for n in D["est"]}}
    if pooled is None:
        raise SystemExit(f"nothing to score: {left_out}")
    res = {"experiment": "E-V36c self-filmed clips, wrists against the bands", "session": session.name, "role": clips[0][1].get("role"),
           "rule": dict(RULE, text="see the module docstring; fixed before the filming"), "clips": used, "left_out": left_out,
           "models": {n: dict(checkpoint=str(ck), kind=kind_of(ck), note=("fine-tuned on MediaPipe output (E-V35): MediaPipe-distilled, not an independent model" if "adapt" in n.lower() else "")) for n, ck in models.items()},
           "band_settings": settings.get("bands"), "band_settings_frozen_from": settings.get("frozen_from"),
           "band_reference_checks": {s: {k: summary[s].get(k) for k in ("visible", "ambiguous", "clutter_median", "larger_than_3x_band_size", "jumps_over_0.2_diagonal",
                                                                          "left_band_on_image_right_while_facing_camera")} for s in used if s in summary},
           "band_warnings": [dict(w, where="when the colours were learned") for w in ((settings.get("learned_on") or {}).get("warnings") or [])]
                            + [dict(w, where=s) for s in used for w in (summary.get(s, {}).get("warnings") or [])],
           "all": score(pooled), "by_tag": {g: score(pooled, pooled["tags"][g]) for g in TAGS if pooled["tags"][g].any()}, "per_clip": per_clip}
    pc = lambda v: "  n/a" if v is None else f"{v * 100:5.1f}"
    names = list(res["all"]["estimators"])

    def table(title, S):
        print(f"\n== {title}: {S['frames']} frames, person box in {S['frames_with_person_box']}, band visible L {pc(S['band_visible'][0])} % R {pc(S['band_visible'][1])} %, "
              f"bands apart {S['frames_bands_apart']}, touching {S['frames_bands_touching']}")
        print(f"   {'estimator':10s} | side L/R       | gross L/R     (no output counted) | close L/R     | collapse | contact kept (n) | output L/R")
        for n in names:
            r = S["estimators"][n]
            print(f"   {n:10s} | {pc(r['side'][0])} {pc(r['side'][1])}   | {pc(r['gross'][0])} {pc(r['gross'][1])}   ({pc(r['gross_missing_counted'][0])} {pc(r['gross_missing_counted'][1])})       | "
                  f"{pc(r['close'][0])} {pc(r['close'][1])}   |  {pc(r['collapse'])}   | {pc(r['contact_kept'])} ({r['contact_frames']:4d})     | {pc(r['coverage'][0])} {pc(r['coverage'][1])}")
    print(f"E-V36c  session {session.name} ({res['role']}), clips {used}" + (f", left out {left_out}" if left_out else ""))
    print("   wrists only, against the band centres (% ; B = person box side). The band is on the forearm, not on the joint: compare the rows with each other.")
    for n, m in res["models"].items():
        if m["note"]:
            print(f"   note: {n} = {m['note']}")
    for w in res["band_warnings"]:
        print(f"   WARNING (band reference, {w['where']}): {w['text']}")
    table("all frames", res["all"])
    print("\n== by prompted step tag: gross L/R (no output counted) and side L/R, per estimator")
    print(f"   {'tag':10s} {'frames':>6s} vis L/R    | " + " | ".join(f"{n:^23s}" for n in names))
    for g, S in res["by_tag"].items():
        cells = []
        for n in names:
            r = S["estimators"][n]
            cells.append(f"{pc(r['gross_missing_counted'][0])} {pc(r['gross_missing_counted'][1])} s{pc(r['side'][0])}{pc(r['side'][1])}")
        print(f"   {g:10s} {S['frames']:6d} {pc(S['band_visible'][0])} {pc(S['band_visible'][1])} | " + " | ".join(cells))
    print("\n== while a band is hidden (position not scored): frames L/R, output present L/R, median movement per frame (B) L/R")
    for n in names:
        h = res["all"]["estimators"][n]["band_hidden"]
        print(f"   {n:10s} {h['frames']}  present {h['output_present']}  step {h['median_step_B']}")
    out = Path(a.out) / session.name; out.mkdir(parents=True, exist_ok=True)
    f = out / "ev36c_scores.json"
    if f.exists():
        f = out / f"ev36c_scores_{time.strftime('%Y%m%d_%H%M%S')}.json"       # an earlier scoring is kept
    json.dump(res, open(f, "w", encoding="utf-8"), indent=1, default=float)
    print("written", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
