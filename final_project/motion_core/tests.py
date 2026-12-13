"""python -m motion_core.tests  — checks with known answers (no data needed)."""
import numpy as np
from . import Motion, postprocess, features, summary, motion_tempo, beat_alignment, save_motion, load_motion, J
from .features import kinematic_beats


def synthetic(T=300, fps=30.0, bpm=120.0, rot=None, posture="standing", cm=False):
    """Upright body; right arm raises/lowers, pausing on every beat at `bpm`."""
    base = np.zeros((17, 3))                      # right-handed, y up, facing +z: the dancer's LEFT is +x
    base[J["l_hip"]], base[J["r_hip"]] = [0.12, 0, 0], [-0.12, 0, 0]
    base[J["l_shoulder"]], base[J["r_shoulder"]] = [0.2, 0.5, 0], [-0.2, 0.5, 0]
    base[J["l_elbow"]], base[J["l_wrist"]] = [0.2, 0.22, 0], [0.2, -0.05, 0]        # left arm straight down
    base[J["nose"]] = [0, 0.75, 0.05]                                                # nose in front (+z)
    for n, x in (("l_eye", 0.03), ("r_eye", -0.03), ("l_ear", 0.07), ("r_ear", -0.07)):
        base[J[n]] = [x, 0.78, 0.0]
    base[J["l_knee"]], base[J["r_knee"]] = [0.12, -0.45, 0], [-0.12, -0.45, 0]
    base[J["l_ankle"]], base[J["r_ankle"]] = [0.12, -0.9, 0], [-0.12, -0.9, 0]
    t = np.arange(T) / fps
    xyz = np.repeat(base[None], T, 0)
    # right arm goes up (out to the dancer's right, -x) on one beat and down on the next: it pauses on every beat
    a = 0.4 * np.pi * (1 - np.cos(np.pi * (bpm / 60.0) * t))
    xyz[:, J["r_elbow"]] = xyz[:, J["r_shoulder"]] + 0.28 * np.stack([-np.sin(a), -np.cos(a), 0 * a], 1)
    xyz[:, J["r_wrist"]] = xyz[:, J["r_shoulder"]] + 0.55 * np.stack([-np.sin(a), -np.cos(a), 0 * a], 1)
    if rot is not None:
        xyz = xyz @ rot.T
    if cm:
        xyz = xyz * 100
    return Motion(xyz=xyz, t=t, conf=np.ones((T, 17)), posture=posture, source="synthetic"), t


def random_rotation(seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    if np.linalg.det(q) < 0:                      # make it a rotation, not a reflection
        q[:, 0] = -q[:, 0]
    return q


def run():
    ok = True
    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name} {info}")

    # 1. straight left arm = 180 deg elbow; hanging arm elevation ~0
    m, _ = synthetic()
    p = postprocess(m)
    f = features(p)
    check("straight elbow ~180", abs(np.nanmedian(f["angles"]["l_elbow"]) - 180) < 1, f"{np.nanmedian(f['angles']['l_elbow']):.1f}")
    check("hanging arm elevation ~0", np.nanmedian(f["angles"]["l_arm_elev"]) < 2, f"{np.nanmedian(f['angles']['l_arm_elev']):.1f}")
    check("upright trunk tilt ~0", np.nanmedian(f["angles"]["trunk_tilt"]) < 1)
    check("canonical: dancer's left is +x, faces +z",
          np.nanmedian(p.xyz[:, J["l_shoulder"], 0]) > 0 and np.nanmedian(p.xyz[:, J["nose"], 2] - p.xyz[:, J["l_ear"], 2]) > 0)
    R = random_rotation(5)
    check("random rotation is proper (det +1)", abs(np.linalg.det(R) - 1) < 1e-9)
    m6, _ = synthetic(rot=R)
    p6 = postprocess(m6)
    check("canonical axes recovered after rotation", np.nanmedian(p6.xyz[:, J["nose"], 2] - p6.xyz[:, J["l_ear"], 2]) > 0
          and np.nanmedian(p6.xyz[:, J["l_shoulder"], 0]) > 0)

    # 1b. hips out of view (close webcam): shoulders define the frame, arm angles still measured
    m7, _ = synthetic()
    m7.xyz[:, [J["l_hip"], J["r_hip"], J["l_knee"], J["r_knee"], J["l_ankle"], J["r_ankle"]]] = np.nan
    p7 = postprocess(m7)
    f7 = features(p7)
    check("hips unseen -> shoulders frame", p7.meta["post"]["canonical"]["mode"] == "shoulders"
          and np.nanmedian(p7.xyz[:, J["l_shoulder"], 0]) > 0 and np.nanmedian(p7.xyz[:, J["nose"], 2] - p7.xyz[:, J["l_ear"], 2]) > 0)
    check("hips unseen -> arm elevation still measured",
          np.nanmax(np.abs(f7["angles"]["r_arm_elev"] - f["angles"]["r_arm_elev"])) < 1.0)

    # 2. canonical axes undo an arbitrary rotation and centimetre units
    m2, _ = synthetic(rot=random_rotation(3), cm=True)
    f2 = features(postprocess(m2))
    check("rotation+cm invariant angles", np.nanmax(np.abs(f2["angles"]["r_arm_elev"] - f["angles"]["r_arm_elev"])) < 0.5)
    check("shoulder width in metres", abs(f2["shoulder_width_m"] - 0.4) < 0.01, f"{f2['shoulder_width_m']:.3f}")

    # 3. tempo from motion and beat alignment
    tmp = motion_tempo(f["upper_speed"], p.fps)
    check("motion tempo = 120 (or half/double)", tmp["bpm"] is not None and min(abs(tmp["bpm"] - b) for b in (60, 120, 240)) < 4, str(tmp))
    one = np.linspace(0, 1, 300) ** 2                       # one slow movement, no repetition
    check("no tempo when nothing repeats", motion_tempo(one, 30.0)["bpm"] is None, str(motion_tempo(one, 30.0)))
    kb = kinematic_beats(f["upper_speed"], p.fps)
    on = beat_alignment(kb, np.arange(0, 10, 0.5))
    off = beat_alignment(kb, np.arange(0.25, 10, 0.5))
    check("beat alignment on-beat > off-beat", on > 0.8 and off < 0.3, f"on {on:.2f} off {off:.2f}")

    # 4. gaps: short gap filled, long gap left missing
    m3, _ = synthetic()
    m3.xyz[100:104, J["r_wrist"]] = np.nan            # 0.13 s
    m3.xyz[200:230, J["r_wrist"]] = np.nan            # 1.0 s
    p3 = postprocess(m3)
    v = p3.valid[:, J["r_wrist"]]
    check("short gap filled", v[100:104].all())
    check("long gap kept missing", (~v[205:225]).all())

    # 5. irregular frame times are resampled to a uniform grid
    m4, t = synthetic()
    m4.t = t + np.random.default_rng(1).uniform(-0.01, 0.01, len(t)); m4.t.sort()
    p4 = postprocess(m4, fps=30)
    check("uniform grid", np.ptp(np.diff(p4.t)) < 1e-9)

    # 6. seated: lower body not analysed
    m5, _ = synthetic(posture="seated")
    p5 = postprocess(m5)
    s5 = summary(p5)
    check("seated excludes knees/ankles", J["l_knee"] not in p5.tracked and s5["mean_speed_lower"] is None
          and s5["range_of_motion_deg"]["l_knee"] is None)

    # 7. save / load round trip
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p.music = {"bpm": 120, "offset_s": 0.0}
        save_motion(p, os.path.join(d, "x"))
        q = load_motion(os.path.join(d, "x"))
        check("round trip", np.allclose(np.nan_to_num(q.xyz), np.nan_to_num(p.xyz), atol=1e-5) and q.music["bpm"] == 120)
        check("summary with bpm has beat alignment", summary(q)["beat_alignment"] is not None)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok




def run_stream():
    """Causal engine agrees with the offline engine on the same input."""
    from .stream import StreamProcessor
    ok = True
    m, t = synthetic(T=300)
    m.xyz = m.xyz + np.random.default_rng(0).normal(0, 0.01, m.xyz.shape)     # ~1 cm jitter, like MediaPipe
    sp = StreamProcessor()
    outs = [sp.push(t[i], m.xyz[i], m.conf[i]) for i in range(len(t))]
    live = np.array([o["angles"]["r_arm_elev"] for o in outs if not o["calibrating"]])
    off = features(postprocess(m))["angles"]["r_arm_elev"][-len(live):]
    err = np.nanmedian(np.abs(live - off))
    c1 = err < 10
    print(f"{'PASS' if c1 else 'FAIL'}  live vs offline arm elevation median |diff| {err:.2f} deg (filter lag allowed)")
    tempo = outs[-1]["tempo"]["bpm"]
    c2 = tempo is not None and min(abs(tempo - b) for b in (60, 120, 240)) < 6
    print(f"{'PASS' if c2 else 'FAIL'}  live tempo {tempo}")
    ms = np.median(sp.rec["ms"])
    c3 = ms < 5
    print(f"{'PASS' if c3 else 'FAIL'}  post-processing per frame {ms:.2f} ms (< 5 ms budget)")
    p = postprocess(sp.to_motion())
    c4 = len(p.t) > 250
    m8, t8 = synthetic(T=120)
    m8.xyz[:, [J["l_hip"], J["r_hip"]]] = np.nan
    sp8 = StreamProcessor()
    o8 = [sp8.push(t8[i], m8.xyz[i], m8.conf[i]) for i in range(len(t8))]
    c5 = sp8.frame_mode == "shoulders" and not o8[-1]["calibrating"] and np.isfinite(o8[-1]["angles"]["r_arm_elev"])
    print(f"{'PASS' if c5 else 'FAIL'}  live: hips unseen -> calibrates on shoulders ({sp8.frame_mode})")
    print(f"{'PASS' if c4 else 'FAIL'}  recorded live session re-analysed offline ({len(p.t)} frames)")
    return c1 and c2 and c3 and c4 and c5



def _dancer(t, delay=0.0, mirror=False, bpm=120.0):
    """One synthetic dancer (3D, right-handed, faces +z): one arm rises and falls with the beat."""
    m, _ = synthetic(T=1)
    base = m.xyz[0].copy()
    side = "l" if mirror else "r"
    sgn = 1.0 if mirror else -1.0                       # the left arm goes out to +x, the right to -x
    a = 0.4 * np.pi * (1 - np.cos(np.pi * (bpm / 60.0) * (t - delay)))
    xyz = np.repeat(base[None], len(t), 0)
    sh = base[J[side + "_shoulder"]]
    for j, L in (("_elbow", 0.28), ("_wrist", 0.55)):
        xyz[:, J[side + j]] = sh + L * np.stack([sgn * np.sin(a), -np.cos(a), 0 * a], 1)
    if mirror:                                           # the other (right) arm hangs straight down
        r = base[J["r_shoulder"]]
        xyz[:, J["r_elbow"]] = r + [0, -0.28, 0]; xyz[:, J["r_wrist"]] = r + [0, -0.55, 0]
    return xyz


def run_phase():
    """HPM-Phase on synthetic signals with a known answer."""
    ok = True
    def check(name, cond, info=""):
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + name, info if not cond else "")
        ok &= bool(cond)
    from .phase import dtw, aligned_similarity, tempo_ratio, OnlineAligner, group_align
    fps = 30.0; t = np.arange(0, 12, 1 / fps)
    f = lambda tt: np.stack([60 * np.sin(2 * np.pi * 0.7 * tt), 40 * np.cos(2 * np.pi * 1.1 * tt) + 10 * np.sin(5 * tt)], 1)
    Xa = f(t)
    r = dtw(Xa, f(t - 0.3), fps)
    check("DTW: 0.3 s delay recovered", abs(np.nanmedian(r["offset_s"][30:-30]) - 0.3) < 0.04, str(np.nanmedian(r["offset_s"])))
    tb = np.arange(0, 12 / 0.8, 1 / fps)
    r = dtw(Xa, f(0.8 * tb), fps, band_s=4.0)
    sim = aligned_similarity(Xa, f(0.8 * tb), r["path_a"], r["path_b"])
    check("DTW: same move at 0.8x speed -> high aligned similarity, tempo ratio ~1.25", sim > 0.95 and abs(tempo_ratio(r["path_a"], r["path_b"]) - 1.25) < 0.05,
          f"sim {sim:.3f} ratio {tempo_ratio(r['path_a'], r['path_b']):.3f}")
    oa = OnlineAligner(fps, 1.0); Xb = f(t - 0.3)
    est = [oa.push(Xa[i], Xb[i]) for i in range(len(t))]
    e = np.array([np.nan if v is None else v for v in est])[60:]
    check("online (causal) aligner: 0.3 s delay", np.nanmean(np.abs(e - 0.3)) < 0.05, f"{np.nanmean(np.abs(e - 0.3)):.3f}")
    # beat constraint (H6, synthetic only): canon of exactly one beat (0.5 s at 120 BPM) on a movement that repeats
    # every 1/0.7 s is ambiguous for plain DTW inside a wide band; the beat prior keeps it on the beat grid
    rb = dtw(Xa, f(t - 0.5), fps, band_s=1.0, beats=0.5)
    check("beat constraint keeps a one-beat canon on the beat grid (synthetic)", abs(np.nanmedian(rb["offset_s"][40:-40]) - 0.5) < 0.04,
          str(np.nanmedian(rb["offset_s"][40:-40])))
    return ok


def run_group():
    """Three synthetic dancers: A and B swap places (crossing), B does A's move 0.3 s later (canon),
    C does it mirrored and leaves the frame for 0.5 s. Detector order is shuffled every frame."""
    from .group import GroupSession, Detection, analyse_group, save_group, load_group
    rng = np.random.default_rng(0)
    fps, T = 30.0, 240
    t = np.arange(T) / fps
    truth = {"A": _dancer(t), "B": _dancer(t, delay=0.3), "C": _dancer(t, mirror=True)}
    u = np.clip((t - 2.5) / 2.0, 0, 1)                                         # A and B swap places in 2.5-4.5 s
    path = {"A": np.stack([0.25 + 0.5 * u, np.full(T, 0.55)], 1),               # A moves left -> right
            "B": np.stack([0.75 - 0.5 * u, np.full(T, 0.56)], 1),               # B moves right -> left (they cross)
            "C": np.stack([np.full(T, 0.5), np.full(T, 0.75)], 1)}               # C stays in front, lower
    scale = {"A": 0.30, "B": 0.30, "C": 0.36}
    sess = GroupSession(source="synthetic")
    owner = {}
    for f in range(T):
        dets, who = [], []
        for k in "ABC":
            if k == "C" and 3.0 <= t[f] < 3.5:
                continue                                  # C briefly out of view
            x3 = truth[k][f]
            xy = path[k][f] + scale[k] * np.stack([x3[:, 0], -x3[:, 1]], 1) + rng.normal(0, 0.002, (17, 2))
            dets.append(Detection(xy=xy, conf=np.full(17, 0.9), xyz=x3 + rng.normal(0, 0.005, x3.shape))); who.append(k)
        order = rng.permutation(len(dets))
        assigned = sess.push(t[f], [dets[i] for i in order])
        for tid, d in assigned.items():
            k = who[[i for i in range(len(dets)) if dets[i] is d][0]]
            owner.setdefault(tid, set()).add(k)
    ok = True
    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'}  {name} {info}")
    persons = sess.persons()
    check("three tracks, no extra IDs", len(persons) == 3, str(persons))
    check("no ID switch through the crossing and the exit", all(len(v) == 1 for v in owner.values()), str(owner))
    rep = analyse_group(sess.to_motions(), sess)
    name = {tid: next(iter(owner[tid])) for tid in persons}
    pr = {(name[p["a"]], name[p["b"]]): p for p in rep["pairs"]}
    ab = pr.get(("A", "B")) or pr.get(("B", "A"))
    sign = 1 if ("A", "B") in pr else -1
    check("A-B: same move, B about 0.3 s later (canon)", ab and ab["relation"] == "same" and abs(sign * ab["lag_s"] - 0.3) < 0.07
          and abs(sign * ab["timing_offset_median_s"] - 0.3) < 0.07 and ab["shape_similarity_time_aligned"] >= 0.8
          and "cannot be told" in ab["note"], {k: v for k, v in (ab or {}).items() if k != "offset_curve_s"})
    check("A-B: readings kept apart (shape high, as-performed low, original offset kept)",
          ab and ab["shape_similarity_time_aligned"] >= 0.8 and ab["similarity_as_performed"] < 0.5
          and ab["rhythm_accent_match_after_offset"] >= ab["rhythm_accent_match_as_performed"], "")
    ac = pr.get(("A", "C")) or pr.get(("C", "A"))
    check("A-C: mirrored, no lag", ac and ac["relation"] == "mirror" and abs(ac["lag_s"]) < 0.07, "")
    fc = rep["formation_changes_s"]
    check("formation change found while A and B swap (2.5-4.5 s)", len(fc) >= 1 and fc[0][0] >= 2.5 and fc[-1][1] <= 5.6, str(fc))
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        p = save_group(sess, os.path.join(d, "g"))
        doc, ms = load_group(p)
        single = load_motion(os.path.join(d, "g_" + persons[0]))       # each person file is a normal .adm
        rep2 = analyse_group(ms, doc)
        check("group file round trip; person files are plain .adm", len(ms) == 3 and len(single.t) > 0
              and len(rep2["pairs"]) == len(rep["pairs"]))
    return ok


if __name__ == "__main__":
    a = run(); print("-- stream --"); b = run_stream(); print("-- group --"); c = run_group()
    print("-- phase --"); d = run_phase()
    print("ALL PASS (offline + stream + group + phase)" if a and b and c and d else "SOME FAILED")
    raise SystemExit(0 if a and b and c and d else 1)
