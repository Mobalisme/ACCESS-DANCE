"""One runner for both inputs: a video file (offline analysis) or a webcam (real-time analysis).
Same estimator, same StreamProcessor, same recording format.

  python -m motion_core.live --source 0 --posture seated --labels "Clap,Arm Cross,Arm Raise,Neutral"
  python -m motion_core.live --source data\\capture_videos\\X.mp4 --posture standing                (every frame, offline)
  python -m motion_core.live --source data\\capture_videos\\X.mp4 --realtime                        (plays at real speed, skips when late)
  python -m motion_core.live --screen "0,0,1280,720" --posture seated                              (a video playing on screen)
  python -m motion_core.live --replay data\\capture_keypoints\\X.npz --no-window      (self-test, no camera/model)

Keys (window): q/Esc quit · r start/stop recording · p standing/seated (when not recording)
               1..9 start/stop the n-th label from --labels (recorded as UNREVIEWED; check before training)
Recording -> <out>/<session>/: video.mp4 (raw frames), motion.adm.npz/json (post-processed, shared format),
             motion_raw.adm.* (filtered live stream as captured), perf.csv (per-frame timing), session.json
Model labels and keypoints recorded live are machine estimates, not ground truth.
"""
import argparse, csv, json, time, platform
from datetime import datetime
from pathlib import Path
import numpy as np
from .skeleton import JOINTS, BONES, MEDIAPIPE33_TO_COCO17, LOWER
from .stream import StreamProcessor
from .post import postprocess
from .motion import save_motion


# ---------- estimators: add HPM-Pose etc. by implementing the same three members ----------
class MediaPipeEstimator:
    """Legacy mp.solutions.pose (same as capture_pipeline.py). Returns COCO-17 world xyz (m, y up, right-handed),
    visibility, and normalised image xy."""
    def __init__(self, complexity=1):
        import mediapipe as mp
        self.name = f"mediapipe_pose_c{complexity}"
        self.pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=complexity,
                                           smooth_landmarks=True, min_detection_confidence=0.5,
                                           min_tracking_confidence=0.5)

    def infer(self, frame_bgr, t):
        import cv2
        res = self.pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if not res.pose_world_landmarks:
            return None, np.zeros(17), np.full((17, 2), np.nan)
        w = res.pose_world_landmarks.landmark
        # MediaPipe world: x right, y down, z away -> (x, -y, -z): right-handed, y up (same as io.load_mediapipe_npz)
        xyz = np.array([(w[i].x, -w[i].y, -w[i].z) for i in MEDIAPIPE33_TO_COCO17])
        conf = np.array([w[i].visibility for i in MEDIAPIPE33_TO_COCO17])
        im = res.pose_landmarks.landmark
        xy = np.array([(im[i].x, im[i].y) for i in MEDIAPIPE33_TO_COCO17])
        return xyz, conf, xy

    def close(self):
        self.pose.close()


class PoseLandmarkerEstimator:
    """MediaPipe Tasks Pose Landmarker (the same model family the web app uses). Several people per frame.
    Needs the model file (download once, see README):
      https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
    infer_multi() returns a list of (xyz17, conf17, xy17), in no particular order (the tracker assigns IDs)."""
    def __init__(self, model_path, num_poses=5):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.name = f"pose_landmarker_tasks(n={num_poses})"
        opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
                                            running_mode=vision.RunningMode.VIDEO, num_poses=num_poses)
        self.lm = vision.PoseLandmarker.create_from_options(opts)
        self.last_ms = -1

    def infer_multi(self, frame_bgr, t):
        import cv2
        ms = max(int(t * 1000), self.last_ms + 1); self.last_ms = ms           # timestamps must increase
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        r = self.lm.detect_for_video(img, ms)
        out = []
        for im, w in zip(r.pose_landmarks, r.pose_world_landmarks):
            idx = MEDIAPIPE33_TO_COCO17
            xyz = np.array([(w[i].x, -w[i].y, -w[i].z) for i in idx])      # right-handed, y up (as everywhere)
            conf = np.array([(im[i].visibility if im[i].visibility is not None else 1.0) for i in idx])
            xy = np.array([(im[i].x, im[i].y) for i in idx])
            out.append((xyz, conf, xy))
        return out

    def infer(self, frame_bgr, t):                                          # single-person use: largest person
        res = self.infer_multi(frame_bgr, t)
        if not res:
            return None, np.zeros(17), np.full((17, 2), np.nan)
        return max(res, key=lambda r: np.ptp(r[2][:, 1]))

    def close(self):
        self.lm.close()


class ReplayGroupEstimator:
    """Self-test for group mode without camera or model: plays several extracted npz files side by side
    (each placed in its own part of the image, optionally moving), in shuffled order every frame."""
    def __init__(self, npzs, swap=False):
        from .io import load_mediapipe_npz
        self.ms = [load_mediapipe_npz(p) for p in npzs]
        self.name, self.i, self.swap = "replay_group", 0, swap
        self.rng = np.random.default_rng(0)
        self.m = self.ms[0]                                       # ReplaySource uses .m.t and .i

    def infer_multi(self, frame_bgr, t):
        i = self.i; self.i += 1
        n = len(self.ms); out = []
        T = len(self.m.t)
        for k, m in enumerate(self.ms):
            x = m.xyz[min(i, len(m.t) - 1)]
            if not np.isfinite(x).any():
                continue
            cx = (k + 0.5) / n
            if self.swap and n >= 2 and k < 2:                     # first two swap places half-way through
                u = np.clip((i / T - 0.4) / 0.2, 0, 1)
                other = (1 - k + 0.5) / n
                cx = cx + (other - cx) * u
            xy = np.stack([cx + x[:, 0] * 0.35, 0.5 - x[:, 1] * 0.35], 1)
            out.append((x, m.conf[min(i, len(m.t) - 1)], xy))
        return [out[j] for j in self.rng.permutation(len(out))]

    def close(self):
        pass


class NoEstimator:
    """Self-test of sources/timing without a pose model."""
    name = "none"
    def infer(self, frame_bgr, t):
        return None, np.zeros(17), np.full((17, 2), np.nan)
    def close(self):
        pass


class ReplayEstimator:
    """Plays back an extracted npz as if a model produced it (tests the loop without camera/model)."""
    def __init__(self, npz):
        from .io import load_mediapipe_npz
        self.m = load_mediapipe_npz(npz)
        self.name, self.i = "replay", 0

    def infer(self, frame_bgr, t):
        i = min(self.i, len(self.m.t) - 1); self.i += 1
        x = self.m.xyz[i]
        if not np.isfinite(x).any():
            return None, np.zeros(17), np.full((17, 2), np.nan)
        xy = np.stack([0.5 + x[:, 0] * 0.6, 0.5 - x[:, 1] * 0.6], 1)    # crude projection for drawing
        return x, self.m.conf[i], xy

    def close(self):
        pass


# ---------- frame sources: one interface, read() -> (ok, frame_bgr, t_seconds, skipped_frames) ----------
class WebcamSource:
    live = True
    def __init__(self, index):
        import cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open webcam {index}")
        self.t0 = time.perf_counter(); self.name = f"webcam:{index}"

    def read(self):
        ok, f = self.cap.read()
        return ok, f, time.perf_counter() - self.t0, 0

    def release(self):
        self.cap.release()


class VideoSource:
    """A video file. realtime=False: every frame, as fast as possible (offline analysis).
    realtime=True: the video plays at its own speed against the wall clock, like a camera:
    if analysis is slower than the video, frames are skipped (counted), never queued.
    Timestamps are always video time, so results line up with the video."""
    def __init__(self, path, realtime=False, speed=1.0):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.realtime, self.speed, self.t0 = realtime, speed, None
        self.wait_ms = 0.0
        self.live = realtime
        self.name = f"video:{Path(path).name}" + (" (real-time)" if realtime else "")

    def read(self):
        skipped = 0
        if self.realtime:
            if self.t0 is None:
                self.t0 = time.perf_counter()
            want = (time.perf_counter() - self.t0) * self.speed          # where the video "is" now
            # skip frames we are already late for (grab() does not decode the image)
            while self.cap.get(self.cv2.CAP_PROP_POS_MSEC) / 1000.0 + 1.0 / self.fps < want:
                if not self.cap.grab():
                    return False, None, 0.0, skipped
                skipped += 1
        ok, f = self.cap.read()
        if not ok:
            return False, None, 0.0, skipped
        t = self.cap.get(self.cv2.CAP_PROP_POS_MSEC) / 1000.0
        if self.realtime:                                                # early: wait for the frame's time
            ahead = t / self.speed - (time.perf_counter() - self.t0)
            self.wait_ms = max(ahead, 0.0) * 1000
            if ahead > 0:
                time.sleep(ahead)
        return True, f, t, skipped

    def release(self):
        self.cap.release()


class ScreenSource:
    """A region of the screen (e.g. a video playing in a browser or media player).
    region = "left,top,width,height" in screen pixels, or "monitor1" for a whole monitor.
    The raw frames are NOT saved by default (the video's copyright belongs to its owner)."""
    live = True
    def __init__(self, region, max_fps=30.0):
        import mss
        self.sct = mss.mss()
        if region.startswith("monitor"):
            self.box = dict(self.sct.monitors[int(region[7:] or 1)])
        else:
            l, t_, w, h = [int(v) for v in region.split(",")]
            self.box = {"left": l, "top": t_, "width": w, "height": h}
        self.min_dt, self.last = 1.0 / max_fps, None
        self.t0 = time.perf_counter(); self.name = f"screen:{region}"

    def read(self):
        now = time.perf_counter()
        if self.last is not None and now - self.last < self.min_dt:
            time.sleep(self.min_dt - (now - self.last))
        self.last = time.perf_counter()
        img = np.asarray(self.sct.grab(self.box))[:, :, :3]               # BGRA -> BGR
        return True, np.ascontiguousarray(img), self.last - self.t0, 0

    def release(self):
        self.sct.close()


class ReplaySource:
    live = False
    def __init__(self, est):
        self.est, self.name = est, "replay"

    def read(self):
        if self.est.i >= len(self.est.m.t):
            return False, None, 0.0, 0
        return True, np.full((480, 640, 3), 40, np.uint8), float(self.est.m.t[self.est.i]), 0

    def release(self):
        pass


# ---------- drawing ----------
def draw(frame, xy, valid, tracked, hud, posture):
    import cv2
    h, w = frame.shape[:2]
    col = (43, 87, 217) if posture == "standing" else (217, 111, 43)       # BGR
    pts = [(int(p[0] * w), int(p[1] * h)) if np.isfinite(p).all() else None for p in xy]
    for a, b in BONES:
        if pts[a] and pts[b] and valid[a] and valid[b]:
            c = col if (a in tracked and b in tracked) else (190, 190, 190)
            cv2.line(frame, pts[a], pts[b], c, 3, cv2.LINE_AA)
    for j, p in enumerate(pts):
        if p and valid[j]:
            cv2.circle(frame, p, 5, col if j in tracked else (190, 190, 190), -1, cv2.LINE_AA)
    y = 24
    for line in hud:
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 22
    return frame


def main():
    import cv2
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--source", help="webcam index (0) or a video file")
    src.add_argument("--screen", help='screen region "left,top,width,height" or "monitor1" (a video playing on screen)')
    src.add_argument("--replay", help="npz from capture_pipeline (self-test)")
    ap.add_argument("--realtime", action="store_true", help="video file: play at its own speed and skip frames when late (like a camera)")
    ap.add_argument("--speed", type=float, default=1.0, help="video file with --realtime: playback speed")
    ap.add_argument("--save-video", action="store_true", help="--screen: also save the captured frames (off by default)")
    ap.add_argument("--no-save-video", action="store_true",
                    help="video file / webcam: do NOT write video.mp4 into the session (keypoints only; e.g. checks on other people's videos)")
    ap.add_argument("--estimator", choices=["mediapipe", "none"], default="mediapipe")
    ap.add_argument("--group", type=int, default=0, help="[preserved, out of scope since 2026-12-11] Standing Group: track up to N dancers (needs --model)")
    ap.add_argument("--model", default="", help="pose_landmarker_full.task (MediaPipe Tasks): solo uses it instead of the legacy model (same as the web Studio)")
    ap.add_argument("--hpm-ckpt", default="", help="ALSO run our HPM-Pose model (solo: on the MediaPipe person box while recording; group [preserved]: every person) "
                    "(one batched forward per frame); saved separately as hpm_<ID>.npz, never mixed with MediaPipe")
    ap.add_argument("--hpm-kind", default="FD", help="operator of the --hpm-ckpt model (F, FD, DHD, ...)")
    ap.add_argument("--hpm-device", default="cuda")
    ap.add_argument("--hpm-select", default="top1", choices=["top1", "structure", "track"],
                    help="top1 = the model's best site per joint (default, as before); structure = E-V26 choice among the top-5 "
                         "per joint with conditional left/right repulsion (not wrists), own-shoulder attraction and limb length; "
                         "track = E-V30/31/32: candidate modes + online limb-length calibration + contact-aware multi-hypothesis "
                         "tracking (research_foundation/hpm/hpm_select.py). With track, --hpm-ckpt may list several checkpoints "
                         "separated by commas (their candidates are pooled)")
    ap.add_argument("--hpm-kappa", type=float, default=None,
                    help="--hpm-select track: weight of shared wrist evidence while the hands are together "
                         "(higher keeps more claps / contacts, lower separates the wrists more); default = the E-V32 choice")
    ap.add_argument("--hpm-beta", type=float, default=None,
                    help="--hpm-select track: while the hands are together, penalty for a wrist whose own evidence is somewhere else "
                         "(higher lets go of a contact sooner); default = the E-V32 choice")
    ap.add_argument("--hpm-no-limb", action="store_true", help="--hpm-select track: no online limb-length calibration (E-V31 behaviour)")
    ap.add_argument("--hpm-box", default="full", choices=["full", "upper"],
                    help="box given to HPM: full = around all MediaPipe joints (as before); upper = around head, arms and hips only, "
                         "so the 128-px crop shows the upper body larger (experimental, E-V33; use with top1 or track)")
    ap.add_argument("--hpm-filter", default="auto", choices=["auto", "one_euro", "none"],
                    help="smoothing of the HPM joints (E-V28 choice D: one-frame outlier gate + One-Euro). auto = on with "
                         "--hpm-select track, off otherwise. The unfiltered joints are always saved as well")
    ap.add_argument("--hpm-flip", action="store_true",
                    help="--hpm-select track: the network also sees the crop mirrored left-right and both candidate sets are pooled "
                         "(E-V39; about twice the model time)")
    ap.add_argument("--hpm-filter-min-cutoff", type=float, default=None, help="One-Euro min cutoff (Hz); default 1.0 (E-V28)")
    ap.add_argument("--hpm-filter-beta", type=float, default=None, help="One-Euro speed coefficient; default 0.3 (E-V28)")
    ap.add_argument("--replay-group", nargs="+", help="self-test of group mode: several npz played side by side")
    ap.add_argument("--swap", action="store_true", help="--replay-group: the first two dancers swap places")
    ap.add_argument("--dummy-ms", type=float, default=0, help="self-test: pretend inference takes this long")
    ap.add_argument("--posture", choices=["standing", "seated"], default="standing")
    ap.add_argument("--complexity", type=int, default=1, help="MediaPipe 0/1/2 (2 = what capture_pipeline uses offline)")
    ap.add_argument("--labels", default="", help='comma list, keys 1..9 toggle them')
    ap.add_argument("--bpm", type=float); ap.add_argument("--chair", default="")
    ap.add_argument("--source-type", choices=["own_recording", "public_dataset", "screen_capture", "video_link", "user_upload"])
    ap.add_argument("--rights", default="", help="licence / owner, e.g. 'self-filmed, P01 consent form 2026-12-10'")
    ap.add_argument("--consent", choices=["yes", "no", "unknown"], default="unknown")
    ap.add_argument("--allowed-use", choices=["research", "training", "product"], default="research")
    ap.add_argument("--out", default="data/live_sessions")
    ap.add_argument("--record", action="store_true", help="start recording immediately")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    if a.hpm_ckpt and "," in a.hpm_ckpt and a.hpm_select != "track":
        ap.error("several --hpm-ckpt checkpoints are pooled only with --hpm-select track")
    labels_names = [s.strip() for s in a.labels.split(",") if s.strip()][:9]
    if a.group or a.replay_group:
        return group_main(a)
    if not (a.source or a.screen or a.replay):
        ap.error("one of --source, --screen, --replay (or --group / --replay-group) is required")
    if a.replay:
        est = ReplayEstimator(a.replay); source = ReplaySource(est)
    else:
        if a.model and a.estimator == "mediapipe":
            est = PoseLandmarkerEstimator(a.model, num_poses=1)      # same model family as the web Studio
        else:
            est = MediaPipeEstimator(a.complexity) if a.estimator == "mediapipe" else NoEstimator()
        if a.screen:
            source = ScreenSource(a.screen)
        elif a.source.isdigit():
            source = WebcamSource(int(a.source))
        else:
            source = VideoSource(a.source, realtime=a.realtime, speed=a.speed)
    live = source.live
    save_frames = not a.replay and (not a.screen or a.save_video) and not a.no_save_video
    total_skipped = 0

    posture = a.posture
    sp = StreamProcessor(posture)
    hpm = None
    if a.hpm_ckpt:
        hpm = _load_hpm(a); hpm["rows"] = []
        from hpm.multi_person import JOINTS as _HJ, boxes_from_keypoints
        hpm["joints"] = list(_HJ); hpm["box"] = boxes_from_keypoints
    rec = None
    fps_ema, last_t, n = None, None, 0
    open_label = {}
    t_start = time.perf_counter()

    def start_recording():
        nonlocal sp
        sid = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{posture}"
        d = Path(a.out) / sid; d.mkdir(parents=True, exist_ok=True)
        sp = StreamProcessor(posture)                 # recording = a fresh stream (own calibration)
        if hpm is not None:
            hpm["rows"] = []                          # each recording keeps only its own HPM rows
        return {"dir": d, "id": sid, "writer": None, "perf": [], "labels": [], "t0": None}

    def stop_recording(r):
        if r["writer"] is not None:
            r["writer"].release()
        for k, s in list(open_label.items()):
            r["labels"].append({"start": s, "end": r["last_t"], "label": labels_names[k], "status": "unreviewed"})
        open_label.clear()
        st = a.source_type or ("public_dataset" if a.replay else "screen_capture" if a.screen
                                else "own_recording" if isinstance(source, WebcamSource) else "video_link")
        prov = {"source_type": st, "rights": a.rights, "allowed_use": a.allowed_use,
                "consent": {"yes": True, "no": False}.get(a.consent)}
        if st == "screen_capture" and a.allowed_use != "research":
            print("note: screen captures of other people's videos are kept research-only unless you hold the rights")
        raw = sp.to_motion(source=r["id"], music={"bpm": a.bpm} if a.bpm else {},
                           chair={"type": a.chair} if (posture == "seated" and a.chair) else {},
                           labels=r["labels"])
        if len(raw.t) < 10:
            print("recording too short, nothing saved"); return
        raw.provenance = prov
        raw.t = raw.t - raw.t[0]
        for L in raw.labels:
            L["start"] -= r["t0"]; L["end"] -= r["t0"]
        save_motion(raw, str(r["dir"] / "motion_raw"))
        st = sp.states()
        np.savez_compressed(r["dir"] / "motion_states.npz", **{k: (v - r["t0"] if k == "t" else v) for k, v in st.items()})
        if hpm is not None and hpm["rows"]:
            extra = {}
            if hpm.get("filter") is not None:         # smoothed copy; `xy` stays the selected, unfiltered position
                extra["xy_filtered"] = np.stack([q[4] for q in hpm["rows"]])
            if hpm.get("select_name") == "track":     # wrist pair: 0 apart, 1 together (came together), 2 together (duplicate suspected)
                extra["pair_state"] = np.array([q[5] for q in hpm["rows"]], np.int8)
            np.savez_compressed(r["dir"] / "hpm_pose.npz", t=np.array([q[0] for q in hpm["rows"]]) - r["t0"],
                                xy=np.stack([q[1] for q in hpm["rows"]]), score=np.stack([q[2] for q in hpm["rows"]]),
                                ms=np.array([q[3] for q in hpm["rows"]]), joints=np.array(hpm["joints"]), **extra)
        try:
            save_motion(postprocess(raw), str(r["dir"] / "motion"))
            processed = True
        except ValueError as e:                       # e.g. nobody in view the whole time
            print("post-processing skipped:", e); processed = False
        with open(r["dir"] / "perf.csv", "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(["frame", "t", "capture_ms", "infer_ms", "post_ms", "total_ms", "frame_gap_ms", "skipped_before"])
            wr.writerows(r["perf"])
        perf = np.array([[np.nan if v == "" else v for v in p[2:]] for p in r["perf"]], dtype=float)
        info = {"session": r["id"], "posture": posture, "estimator": est.name, "source": source.name,
                "files": {"motion_raw": "MediaPipe estimate after the live filter (source axes)",
                          "motion_states.npz": "raw model estimate / filtered / per-joint state (observed, held, missing)",
                          "hpm_pose.npz": None if hpm is None else
                          "OUR HPM-Pose model: 8 upper-body joints, 2D image coords 0..1, box from the MediaPipe pose; "
                          "kept separate from MediaPipe"},
                "hpm": None if hpm is None else {"model": f"HPM-Pose {hpm['kind']}", "ckpt": hpm["ckpt"], "device": hpm["device"],
                                                  "select": hpm.get("select_name", "top1"), "box": a.hpm_box,
                                                  "select_settings": hpm.get("select_info") or None,
                                                  "filter": hpm.get("filter_info"),
                                                  "arrays": "xy = selected joints (unfiltered)"
                                                            + ("; xy_filtered = gate + One-Euro copy" if hpm.get("filter") is not None else "")
                                                            + ("; pair_state = wrist pair 0 apart / 1 together / 2 duplicate suspected"
                                                               if hpm.get("select_name") == "track" else ""),
                                                  "frames": len(hpm["rows"]),
                                                  "median_ms": float(np.median([q[3] for q in hpm["rows"]])) if hpm["rows"] else None},
                "provenance": prov,
                "video_saved": save_frames, "post_processed": processed,
                "skipped_frames(video real-time)": int(np.nansum(perf[:, 5])) if isinstance(source, VideoSource) and source.realtime else None,
                "realtime_input": live, "frames": len(r["perf"]),
                "median_ms": dict(zip(["capture", "infer", "post", "total"], np.nanmedian(perf[:, :4], 0).round(2).tolist())),
                "p95_total_ms": float(np.nanpercentile(perf[:, 3], 95).round(2)),
                "effective_fps": round(len(r["perf"]) / max(r["last_t"] - r["t0"], 1e-3), 2),
                "dropped_frames(gap>1.5x median)": int((perf[:, 4] > 1.5 * np.nanmedian(perf[:, 4])).sum()) if live else None,
                "labels_status": "unreviewed (keyboard, during capture)", "machine": platform.platform(),
                "note": "keypoints and labels are model estimates; review before using as training targets"}
        with open(r["dir"] / "session.json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        print("saved", r["dir"], json.dumps(info["median_ms"]), "fps", info["effective_fps"])

    if a.record:
        rec = start_recording()
    while True:
        t_cap0 = time.perf_counter()
        ok, frame, t, skipped = source.read()
        if not ok:
            break
        total_skipped += skipped
        capture_ms = (time.perf_counter() - t_cap0) * 1000 - getattr(source, "wait_ms", 0.0)   # pacing sleep is not work

        t_inf0 = time.perf_counter()
        xyz, conf, xy = est.infer(frame, t)
        if a.dummy_ms:
            time.sleep(a.dummy_ms / 1000)
        infer_ms = (time.perf_counter() - t_inf0) * 1000
        if xyz is None:
            xyz = np.full((17, 3), np.nan)
        hpm_draw = None
        if hpm is not None and (rec is not None or not a.no_window):   # 2026-12-12: also runs for the preview, saved only while recording
            h_, w_ = frame.shape[:2]
            px = np.asarray(xy, float) * [w_, h_]
            ok_ = np.isfinite(px).all(-1) & (np.asarray(conf) >= 0.5)
            box = hpm["box"](px, ok_)
            if box is not None and a.hpm_box == "upper":      # E-V33: zoom on the upper body; the 5th value keeps body-relative limits
                up = ok_.copy(); up[13:] = False
                ub = hpm["box"](px, up, 0.15) if up.sum() >= 4 else None
                if ub is not None:
                    box = ub + (max(box[2], box[3]) / max(ub[2], ub[3]),)
            if box is not None:
                th = time.perf_counter()
                o = hpm["mp"].infer(frame[:, :, ::-1].copy(), {"P": box}, select=hpm.get("select"), t=t)["P"]
                jf = hpm["filter"].step(o["joints"], t) if hpm.get("filter") is not None else None
                st_ = hpm["select"].last["P"]["state"] if hpm.get("select_name") == "track" else -1
                hpm_draw = (o["joints"] if jf is None else jf, st_)
                if rec is not None:
                    hpm["rows"].append((t, o["joints"] / [w_, h_], o["score"], (time.perf_counter() - th) * 1000,
                                        None if jf is None else jf / [w_, h_], st_))
        out = sp.push(t, xyz, conf, xy)
        post_ms = sp.rec["ms"][-1]
        total_ms = capture_ms + infer_ms + post_ms
        gap = (t - last_t) * 1000 if last_t is not None else np.nan
        inst = 1000.0 / max(gap, 1e-3) if np.isfinite(gap) else None
        fps_ema = inst if fps_ema is None else (0.9 * fps_ema + 0.1 * inst if inst else fps_ema)
        last_t = t; n += 1

        if rec is not None:
            if rec["t0"] is None:
                rec["t0"] = t
            rec["last_t"] = t
            rec["perf"].append([n, round(t, 4), round(capture_ms, 2), round(infer_ms, 2), round(post_ms, 3),
                                round(total_ms, 2), round(gap, 2) if np.isfinite(gap) else "", skipped])
            if save_frames:
                if rec["writer"] is None:
                    h, w = frame.shape[:2]
                    rec["writer"] = cv2.VideoWriter(str(rec["dir"] / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                    max(10.0, min(60.0, fps_ema or 30.0)), (w, h))
                rec["writer"].write(frame)

        if not a.no_window:
            hud = [f"{est.name} | {posture} | {source.name}  {fps_ema or 0:.1f} fps  "
                   f"infer {infer_ms:.1f} ms  total {total_ms:.1f} ms" + (f"  skipped {total_skipped}" if total_skipped else "")]
            if out.get("calibrating"):
                hud.append("calibrating: stand/sit still facing the camera")
            else:
                g = out["angles"]
                hud.append(f"arm elev L {g['l_arm_elev']:.0f}  R {g['r_arm_elev']:.0f}   elbow L {g['l_elbow']:.0f}  R {g['r_elbow']:.0f}"
                           f"   trunk tilt {g['trunk_tilt']:.0f}")
                hud.append(f"motion tempo {out['tempo']['bpm'] or '-'} BPM   conf {np.mean(conf):.2f}")
            if rec is not None:
                hud.append("REC " + rec["id"] + ("  label: " + ", ".join(labels_names[k] for k in open_label) if open_label else ""))
            elif labels_names:
                hud.append("labels: " + "  ".join(f"{i + 1}={s}" for i, s in enumerate(labels_names)) + "   r=record")
            tracked = set(sp.tracked)
            if hpm_draw is not None:
                hud.append("HPM (yellow): " + hpm.get("select_name", "top1") + ("" if hpm.get("filter") is None else " + filter")
                           + {0: "", 1: "  hands together", 2: "  duplicate suspected", -1: ""}[hpm_draw[1]])
            disp = draw(frame.copy(), xy, out["valid"], tracked, hud, posture)
            if hpm_draw is not None:                  # our model's 8 upper-body joints, kept visually apart from MediaPipe
                hj = [(int(round(float(q_[0]))), int(round(float(q_[1])))) for q_ in hpm_draw[0]]
                for a_, b_ in ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7)):
                    cv2.line(disp, hj[a_], hj[b_], (0, 215, 255), 2, cv2.LINE_AA)
                for q_ in hj:
                    cv2.circle(disp, q_, 4, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.imshow("ACCESS DANCE live", disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("r"):
                if rec is None:
                    rec = start_recording()
                else:
                    stop_recording(rec); rec = None
            if key == ord("p") and rec is None:
                posture = "seated" if posture == "standing" else "standing"; sp = StreamProcessor(posture)
            if ord("1") <= key <= ord("9") and rec is not None:
                k = key - ord("1")
                if k < len(labels_names):
                    if k in open_label:
                        rec["labels"].append({"start": open_label.pop(k), "end": t, "label": labels_names[k], "status": "unreviewed"})
                    else:
                        open_label[k] = t
        if a.max_frames and n >= a.max_frames:
            break

    if rec is not None:
        stop_recording(rec)
    est.close()
    source.release()
    if total_skipped:
        print(f"skipped {total_skipped} video frames to keep up with real time")
    if not a.no_window:
        cv2.destroyAllWindows()


PALETTE = [(58, 96, 226), (219, 111, 47), (98, 160, 46), (170, 80, 190), (40, 180, 200), (200, 160, 40), (120, 120, 120)]


def group_main(a):
    """Standing Group: same inputs as solo (file / --realtime / webcam / screen), several dancers tracked.
    Keys: q quit, r start/stop recording. Recording -> <out>/<session>/group.group.json + group_P01.adm.* ...
    + analysis.json (pairwise synchrony with lag/mirroring, timing, formation, distances)."""
    import cv2
    from .group import GroupSession, Detection, save_group, analyse_group
    if a.replay_group:
        est = ReplayGroupEstimator(a.replay_group, swap=a.swap); source = ReplaySource(est)
    else:
        if not a.model:
            raise SystemExit("--group needs --model pose_landmarker_full.task (MediaPipe Tasks); see README")
        est = PoseLandmarkerEstimator(a.model, num_poses=max(a.group, 1))
        if a.screen:
            source = ScreenSource(a.screen)
        elif a.source and a.source.isdigit():
            source = WebcamSource(int(a.source))
        else:
            source = VideoSource(a.source, realtime=a.realtime, speed=a.speed)
    st = a.source_type or ("public_dataset" if a.replay_group else "screen_capture" if a.screen
                           else "own_recording" if isinstance(source, WebcamSource) else "video_link")
    prov = {"source_type": st, "rights": a.rights, "allowed_use": a.allowed_use, "consent": {"yes": True, "no": False}.get(a.consent)}
    sess = GroupSession(source=source.name, provenance=prov) if (a.record or a.no_window) else None
    view = GroupSession(source=source.name)                          # tracking for display even when not recording
    hpm = _load_hpm(a) if a.hpm_ckpt else None
    n, perf = 0, []
    while True:
        t0 = time.perf_counter()
        ok, frame, t, skipped = source.read()
        if not ok:
            break
        t1 = time.perf_counter()
        res = est.infer_multi(frame, t)
        t2 = time.perf_counter()
        dets = [Detection(xy=xy, conf=c, xyz=x) for x, c, xy in res]
        target = sess if sess is not None else view
        assigned = target.push(t, dets)
        t3 = time.perf_counter()
        hpm_ms = None
        if hpm is not None and assigned:
            h_, w_ = frame.shape[:2]
            boxes = {tid: (d.bbox[0] * w_, d.bbox[1] * h_, (d.bbox[2] - d.bbox[0]) * w_, (d.bbox[3] - d.bbox[1]) * h_)
                     for tid, d in assigned.items() if d.bbox is not None}
            out = hpm["mp"].infer(frame[:, :, ::-1].copy(), boxes)      # BGR -> RGB; results keyed by track id
            for tid, o in out.items():
                hpm["rows"].setdefault(tid, []).append((t, o["joints"] / [w_, h_], o["score"]))
            hpm_ms = round((time.perf_counter() - t3) * 1000, 2)
        perf.append([n, round(t, 4), len(dets), round((t1 - t0) * 1000, 2), round((t2 - t1) * 1000, 2), round((t3 - t2) * 1000, 3), skipped, hpm_ms])
        n += 1
        if not a.no_window:
            img = frame.copy(); h, w = img.shape[:2]
            for tid, d in assigned.items():
                col = PALETTE[(int(tid[1:]) - 1) % len(PALETTE)]
                pts = [(int(p[0] * w), int(p[1] * h)) if np.isfinite(p).all() else None for p in d.xy]
                for i, j in BONES:
                    if pts[i] and pts[j]:
                        cv2.line(img, pts[i], pts[j], col, 3, cv2.LINE_AA)
                bx = d.bbox
                cv2.putText(img, tid, (int(bx[0] * w), max(14, int(bx[1] * h) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
            hud = f"{est.name} | {len(dets)} people | infer {(t2 - t1) * 1000:.0f} ms" + ("  REC" if sess is not None else "  r=record")
            cv2.putText(img, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("ACCESS DANCE group", img)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("r"):
                if sess is None:
                    sess = GroupSession(source=source.name, provenance=prov)
                else:
                    _save_group_session(sess, a, perf, est, hpm); sess = None
        if a.max_frames and n >= a.max_frames:
            break
    if sess is not None:
        _save_group_session(sess, a, perf, est, hpm)
    est.close(); source.release()
    if not a.no_window:
        cv2.destroyAllWindows()


def _load_hpm(a):
    """Our HPM-Pose operator network (research_foundation/data_rebuild/rgb_operator_study.py) for per-track batches."""
    import importlib.util, sys as _s
    import torch
    root = Path(__file__).resolve().parents[1] / "research_foundation"
    _s.path.insert(0, str(root))
    from hpm.multi_person import HPMMultiPerson
    spec = importlib.util.spec_from_file_location("ros", root / "data_rebuild" / "rgb_operator_study.py")
    ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)
    ckpts = [c.strip() for c in a.hpm_ckpt.split(",") if c.strip()]
    sel_name = getattr(a, "hpm_select", "top1")
    if len(ckpts) > 1 and sel_name != "track":
        raise SystemExit("several --hpm-ckpt checkpoints are pooled only with --hpm-select track")
    flip = bool(getattr(a, "hpm_flip", False))
    if flip and sel_name != "track":
        raise SystemExit("--hpm-flip is used only with --hpm-select track")
    nets = []
    for c in ckpts:
        net = ros.OperatorNet(a.hpm_kind)
        if c != "random":                                         # "random" = wiring self-test only
            net.load_state_dict(torch.load(c, map_location="cpu"))
        nets.append(net)
    net = nets if len(nets) > 1 else nets[0]
    dev = a.hpm_device if (a.hpm_device == "cpu" or torch.cuda.is_available()) else "cpu"
    select = None; sel_info = {}; filt = None; filt_info = None
    fmode = getattr(a, "hpm_filter", "auto")
    if sel_name == "track" or fmode == "one_euro":
        from hpm import hpm_select as HSel
        if sel_name == "track":
            kappa = HSel.LIVE_DEFAULT["kappa"] if getattr(a, "hpm_kappa", None) is None else a.hpm_kappa
            beta = HSel.LIVE_DEFAULT["beta"] if getattr(a, "hpm_beta", None) is None else a.hpm_beta
            limb = None if getattr(a, "hpm_no_limb", False) else {}
            select = HSel.LiveSelector(kappa=kappa, beta=beta, limb=limb)
            sel_info = {"method": "E-V30 modes + E-V32 limb calibration + E-V31 contact-aware tracking", "kappa": kappa, "beta": beta,
                        "limb_calibration": limb is not None, "checkpoints_pooled": len(ckpts), "mirrored_pass": flip,
                        "evaluation": "development evaluation on UTD-MHAD only (EXPERIMENTS E-V31/E-V32); "
                                      "left/right target 0.98 not reached"}
        if fmode == "one_euro" or (fmode == "auto" and sel_name == "track"):
            fkw = {k: v for k, v in (("min_cutoff", getattr(a, "hpm_filter_min_cutoff", None)), ("beta", getattr(a, "hpm_filter_beta", None))) if v is not None}
            filt = HSel.JointFilter(**fkw)
            filt_info = {"method": "outlier gate + One-Euro (E-V28 choice D)", "min_cutoff": filt.min_cutoff, "beta": filt.beta,
                         "gate_torso": filt.g}
    if sel_name == "structure":
        spec2 = importlib.util.spec_from_file_location("ev26", root / "data_rebuild" / "ev26_select.py")
        ev26 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(ev26)
        w = ev26.SETTINGS["rep0w+side+len"]
        select = lambda cand, prob: ev26.decode(cand, np.log(prob + 1e-6), w)
    return {"mp": HPMMultiPerson(net, dev, flip=flip), "rows": {}, "kind": a.hpm_kind, "ckpt": a.hpm_ckpt, "device": dev,
            "select": select, "select_name": sel_name, "select_info": sel_info, "filter": filt, "filter_info": filt_info}


def _save_group_session(sess, a, perf, est, hpm=None):
    from .group import save_group, analyse_group
    if len(sess.t) < 10 or not sess.persons():
        print("recording too short or nobody tracked, nothing saved"); return
    sid = datetime.now().strftime("%Y%m%d_%H%M%S") + "_group"
    d = Path(a.out) / sid; d.mkdir(parents=True, exist_ok=True)
    motions = sess.to_motions()
    save_group(sess, d / "group", motions)
    rep = analyse_group(motions, sess)
    with open(d / "analysis.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    P = np.array([p[2:6] for p in perf], dtype=float)
    info = {"session": sid, "estimator": est.name, "frames": len(perf), "people_per_frame_max": int(P[:, 0].max()),
            "median_ms": {"capture": float(np.median(P[:, 1])), "infer": float(np.median(P[:, 2])), "track": float(np.median(P[:, 3]))},
            "p95_infer_ms": float(np.percentile(P[:, 2], 95)), "id_events": len(sess.tracker.id_events),
            "persons": sess.persons(), "note": "IDs are session-local labels, not identities"}
    with open(d / "session.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    if hpm is not None and hpm["rows"]:
        from hpm.multi_person import JOINTS as HJ
        for tid, rows in hpm["rows"].items():
            np.savez_compressed(d / f"hpm_{tid}.npz", t=np.array([r[0] for r in rows]), xy=np.stack([r[1] for r in rows]),
                                score=np.stack([r[2] for r in rows]), joints=np.array(HJ))
        hm = [p[7] for p in perf if len(p) > 7 and p[7] is not None]
        info["hpm"] = {"model": f"HPM-Pose {hpm['kind']}", "ckpt": hpm["ckpt"], "device": hpm["device"],
                       "files": [f"hpm_{tid}.npz" for tid in hpm["rows"]], "median_ms_per_frame": float(np.median(hm)) if hm else None,
                       "note": "our own model, 8 upper-body joints, 2D image coords (0..1); boxes and IDs come from the "
                               "MediaPipe tracks; kept separate from the MediaPipe results (group_P*.adm)"}
        with open(d / "session.json", "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
    print("saved", d, "persons", sess.persons())
    for p in rep["pairs"]:
        print(f"  {p['a']}-{p['b']}: {p['relation']} | shape (time-aligned) {p.get('shape_similarity_time_aligned')} | "
              f"as performed {p['corr_at_zero_lag']} | timing offset {p.get('timing_offset_median_s')} s | "
              f"tempo B/A {p.get('tempo_ratio_b_over_a')} | {p['note']}")


if __name__ == "__main__":
    main()
