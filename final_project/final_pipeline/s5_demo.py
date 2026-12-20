"""Final pipeline, step 5: demo video = the unseen test video with the predicted action drawn on it.

Needs the test video itself (data/own_recordings/<session>/<clip>.mp4, kept on this PC) and the predictions of step 4
(results_final/test/<clip>/windows.csv).  Every frame shows:
  - PREDICTED: the model's class for the 2 s around this moment, with its confidence (bar)
  - PROMPT: what the screen asked for at this moment
  - a green "correct" / red "WRONG" mark while a class is prompted, orange "outside the classes" for the three extra moves
  - the MediaPipe 2D skeleton and a strip with the whole timeline (top: prompt, bottom: prediction)
The first 3 seconds list the class names.  The result is an MP4 for E-class (not committed: *.mp4 is ignored by git).

Run from final_project/:
    python final_pipeline/s5_demo.py --session 20261220_B --clip B04_test_seated_t1 --model final
"""
import argparse
import csv
import shutil
import subprocess

import cv2
import numpy as np

import common as C

COL = {"Clap": (224, 125, 37), "Arm Cross": (48, 114, 244), "Arm Raise": (148, 184, 0), "Neutral": (0, 166, 242)}   # BGR, same colours as the report figures
ORANGE, LIGHT, GREEN, RED, WHITE, DARK = (110, 110, 110), (215, 215, 215), (35, 172, 10), (61, 60, 220), (255, 255, 255), (30, 30, 30)   # ORANGE = "outside the classes" (grey)
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28), (0, 11), (0, 12)]


def put(img, text, org, scale=0.8, color=WHITE, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def strip(width, steps, rows, model, total):
    """Timeline image: prompt (top half) and prediction (bottom half)."""
    img = np.full((46, width, 3), 40, np.uint8)
    for s in steps:
        a, b = int(s["start_s"] / total * width), int(s["end_s"] / total * width)
        c = COL.get(s["step_label"], ORANGE if "outside_classes" in s["tags"] else (90, 90, 90))
        img[2:22, a:b] = c
    for r in rows:
        a, b = int((r["centre_s"] - C.STRIDE / 2) / total * width), int((r["centre_s"] + C.STRIDE / 2) / total * width)
        img[24:44, max(a, 0):b] = COL[r[f"{model}_pred"]]
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="20261220_B")
    ap.add_argument("--clip", default="B04_test_seated_t1")
    ap.add_argument("--model", default="final")
    ap.add_argument("--out", default="")
    ap.add_argument("--height", type=int, default=720, help="height of the final MP4 (smaller = smaller file)")
    ap.add_argument("--crf", type=int, default=28, help="H.264 quality (higher = smaller file)")
    a = ap.parse_args()
    video = C.ROOT / "data" / "own_recordings" / a.session / f"{a.clip}.mp4"
    res = C.RESULTS / "test" / a.clip
    with (res / "windows.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["centre_s"] = float(r["centre_s"])
    centres = np.array([r["centre_s"] for r in rows])
    steps = [s for s in C.read_labels(a.session) if s["clip"] == a.clip]
    total = steps[-1]["end_s"]
    z = np.load(C.KP / a.session / f"{a.clip}.npz", allow_pickle=True)
    t_all, xy = np.asarray(z["frame_time_s"]), z["image_xy"]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    W, Hh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_dir = C.RESULTS / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    final = (C.ROOT / a.out) if a.out else out_dir / f"ACCESS_DANCE_demo_{a.clip}.mp4"
    raw = final.with_name(final.stem + "_raw.mp4")
    wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, Hh))
    tl = strip(W, steps, rows, a.model, total)
    k = W / 1280.0
    i, n_wrong, n_scored = 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= len(t_all):
            break
        t = float(t_all[i])
        r = rows[int(np.argmin(np.abs(centres - t)))]
        pred, conf = r[f"{a.model}_pred"], float(r[f"{a.model}_conf"])
        step = next((s for s in steps if s["start_s"] <= t < s["end_s"]), steps[-1])
        prompt, tags = step["step_label"], step["tags"]
        # skeleton
        p = xy[i]
        if not np.isnan(p).any():
            pts = (p * [W, Hh]).astype(int)
            for u, v in BONES:
                cv2.line(frame, tuple(pts[u]), tuple(pts[v]), (255, 255, 255), max(1, int(2 * k)), cv2.LINE_AA)
            for j in (11, 12, 13, 14, 15, 16, 23, 24):
                cv2.circle(frame, tuple(pts[j]), max(2, int(4 * k)), (0, 255, 255), -1, cv2.LINE_AA)
        # top panel
        cv2.rectangle(frame, (0, 0), (W, int(118 * k)), DARK, -1)
        put(frame, "PREDICTED", (int(20 * k), int(34 * k)), 0.6 * k, LIGHT, 1)
        cv2.rectangle(frame, (int(20 * k), int(50 * k)), (int(44 * k), int(96 * k)), COL[pred], -1)
        put(frame, pred, (int(58 * k), int(90 * k)), 1.7 * k, WHITE, max(2, int(4 * k)))
        x0, x1 = int(430 * k), int(690 * k)
        cv2.rectangle(frame, (x0, int(60 * k)), (x1, int(84 * k)), (90, 90, 90), -1)
        cv2.rectangle(frame, (x0, int(60 * k)), (x0 + int((x1 - x0) * conf), int(84 * k)), COL[pred], -1)
        put(frame, f"confidence {conf:.2f}", (x0, int(46 * k)), 0.6 * k, LIGHT, 1)
        put(frame, "PROMPT", (int(760 * k), int(34 * k)), 0.6 * k, LIGHT, 1)
        if prompt in C.CLASSES:
            cv2.rectangle(frame, (int(760 * k), int(54 * k)), (int(778 * k), int(90 * k)), COL[prompt], -1)
            put(frame, prompt, (int(790 * k), int(84 * k)), 1.2 * k, WHITE, max(2, int(3 * k)))
            good = pred == prompt
            in_core = r["scored"] == "1" and r["prompt"] == prompt
            if in_core:
                n_scored += 1; n_wrong += (not good)
            put(frame, "correct" if good else "WRONG", (int(1080 * k), int(84 * k)), 1.1 * k, GREEN if good else RED, max(2, int(3 * k)))
            if not good:
                cv2.rectangle(frame, (0, 0), (W - 1, Hh - 1), RED, max(4, int(10 * k)))
        elif "outside_classes" in tags:
            put(frame, prompt, (int(760 * k), int(84 * k)), 1.2 * k, WHITE, max(2, int(3 * k)))
            put(frame, "outside the classes (no right answer)", (int(760 * k), int(110 * k)), 0.6 * k, LIGHT, max(1, int(2 * k)))
            cv2.rectangle(frame, (0, 0), (W - 1, Hh - 1), ORANGE, max(4, int(10 * k)))
        else:
            put(frame, "(hold still)", (int(760 * k), int(84 * k)), 1.0 * k, LIGHT, max(1, int(2 * k)))
        # timeline
        y0 = Hh - tl.shape[0] - int(8 * k)
        frame[y0:y0 + tl.shape[0]] = tl
        x = int(t / total * W)
        cv2.line(frame, (x, y0 - 6), (x, y0 + tl.shape[0] + 4), WHITE, 2)
        put(frame, "prompt", (6, y0 + 16), 0.45, WHITE, 1); put(frame, "predicted", (6, y0 + 39), 0.45, WHITE, 1)
        # opening caption: class names only
        if t < 3.0:
            cv2.rectangle(frame, (int(240 * k), int(250 * k)), (int(1040 * k), int(470 * k)), DARK, -1)
            put(frame, "ACCESS DANCE - seated action recognition", (int(270 * k), int(300 * k)), 0.9 * k, WHITE, 2)
            put(frame, "test video (not used for training)", (int(270 * k), int(340 * k)), 0.7 * k, LIGHT, 1)
            for q, c in enumerate(C.CLASSES):
                cv2.rectangle(frame, (int((270 + 190 * q) * k), int(390 * k)), (int((284 + 190 * q) * k), int(414 * k)), COL[c], -1)
                put(frame, c, (int((292 + 190 * q) * k), int(410 * k)), 0.8 * k, WHITE, 2)
        wr.write(frame)
        i += 1
    cap.release(); wr.release()
    print(f"{i} frames written; frames inside scored class windows: {n_scored}, of them wrong: {n_wrong}")
    ff = shutil.which("ffmpeg")
    if not ff:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ff = None
    if ff and subprocess.run([ff, "-y", "-v", "error", "-i", str(raw), "-vf", f"scale=-2:{a.height}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf),
                              "-movflags", "+faststart", str(final)]).returncode == 0:
        raw.unlink()
        print("demo (H.264):", final)
    else:
        raw.replace(final)
        print("demo (mp4v; ffmpeg not found for H.264 re-encoding):", final)
