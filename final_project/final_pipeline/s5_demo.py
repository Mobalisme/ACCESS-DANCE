"""Final pipeline, step 5: demo video = the unseen test video with the model's prediction next to it.

Needs the test video itself (data/own_recordings/<session>/<clip>.mp4, kept on this PC) and the predictions of step 4
(results_final/test/<clip>/windows.csv, test_results.json).

What the demo shows (1280x720, about 1 min 45 s for the seated test video):
  - 3 s opening card with the class names
  - every prompted segment of the test video, in the original order: the 16 class segments and the 3 moves outside the
    classes.  Only the "hold still" waits between the prompts are cut; the clock on the video is the original time.
  - left: the video with the MediaPipe upper-body skeleton.  A red frame = the model is wrong at this moment.
  - right: the predicted class, the probability of each class, what the screen asked for, and correct / wrong.
    The first ~1 s and last ~0.7 s of a segment are not scored (the 2 s window still contains the wait before / after),
    so a mismatch there is shown as "not scored", exactly as in step 4.
  - bottom: one chip per segment; after a segment has played, its result (segment prediction of step 4) appears under it.
Nothing is recomputed here: labels, probabilities and segment results are read from the files of step 4.
The result is an MP4 for E-class (not committed: *.mp4 is ignored by git).

Run from final_project/:
    python final_pipeline/s5_demo.py                       # seated test video, final model
    python final_pipeline/s5_demo.py --clip B02_test_standing_t1
"""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import common as C

W, H, VW, VH, FPS = 1280, 720, 960, 540, 30
PW, BH = W - VW, H - VH
HEX = {"Clap": "#257de0", "Arm Cross": "#f47230", "Arm Raise": "#00b894", "Neutral": "#f2a600"}   # same colours as the report figures
BG, BG2, TRACK, MUTED, WHITE, GREY = "#16181d", "#0f1114", "#2a2e37", "#9aa0aa", "#ffffff", "#5a5f6a"
GOOD, BAD = "#12a150", "#e5484d"
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
JOINTS = (11, 12, 13, 14, 15, 16)

REG = ["C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
       "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]
BOLD = ["C:/Windows/Fonts/malgunbd.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"]
LATIN = ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
LATIN_B = ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]


def first(paths):
    return next((p for p in paths if Path(p).exists()), None)


KO = first(REG) is not None                      # a Korean font exists -> Korean captions, otherwise English
FONT_R, FONT_B = first(REG) or first(LATIN), first(BOLD) or first(REG) or first(LATIN_B) or first(LATIN)
_fonts = {}


def F(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        path = FONT_B if bold else FONT_R
        _fonts[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    return _fonts[key]


def tr(ko, en):
    return ko if KO else en


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def mix(a, b, w):
    """Colour a at weight w over colour b."""
    return tuple(int(round(x * w + y * (1 - w))) for x, y in zip(rgb(a), rgb(b)))


def bgr(img):
    return np.ascontiguousarray(np.asarray(img.convert("RGB"))[:, :, ::-1])


def fit(d, text, width, size, bold=True, least=18):
    while size > least and d.textlength(text, font=F(size, bold)) > width:
        size -= 2
    return F(size, bold)


def mark(d, cx, cy, r, good):
    """Check mark or cross inside a filled circle."""
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=GOOD if good else BAD)
    w = max(2, r // 4)
    if good:
        d.line([(cx - r * 0.45, cy + r * 0.02), (cx - r * 0.12, cy + r * 0.38), (cx + r * 0.48, cy - r * 0.32)], fill=WHITE, width=w, joint="curve")
    else:
        k = r * 0.38
        d.line([(cx - k, cy - k), (cx + k, cy + k)], fill=WHITE, width=w)
        d.line([(cx - k, cy + k), (cx + k, cy - k)], fill=WHITE, width=w)


def short(name):
    return {"Arm Cross": "Cross", "Arm Raise": "Raise"}.get(name, name.split()[-1])


def panel(pred, probs, prompt, outside, verdict):
    """Right side: prediction, class probabilities, what was asked, verdict."""
    im = Image.new("RGB", (PW, VH), BG)
    d = ImageDraw.Draw(im)
    x0, x1 = 24, PW - 24
    d.text((x0, 30), tr("모델의 예측", "MODEL PREDICTION"), font=F(15), fill=MUTED, anchor="lm")
    c = HEX[pred]
    d.rounded_rectangle((x0, 50, x1, 132), 10, fill=c)
    d.rounded_rectangle((x0 + 12, 50, x1, 132), 10, fill=mix(c, BG, 0.22))
    d.rectangle((x0 + 12, 50, x0 + 24, 132), fill=mix(c, BG, 0.22))
    d.text((x0 + 28, 91), pred, font=fit(d, pred, x1 - x0 - 44, 44), fill=WHITE, anchor="lm")

    d.text((x0, 164), tr("클래스별 확률", "CLASS PROBABILITIES"), font=F(15), fill=MUTED, anchor="lm")
    for k, name in enumerate(C.CLASSES):
        y, p, top = 198 + 38 * k, float(probs[k]), name == pred
        d.text((x0, y), name, font=F(16, top), fill=WHITE if top else MUTED, anchor="lm")
        d.rounded_rectangle((122, y - 7, 228, y + 7), 7, fill=TRACK)
        d.rounded_rectangle((122, y - 7, 122 + max(14, int(106 * p)), y + 7), 7, fill=HEX[name] if top else mix(HEX[name], BG, 0.55))
        d.text((x1, y), f"{p:.2f}", font=F(16, top), fill=WHITE if top else MUTED, anchor="rm")

    d.line((x0, 346, x1, 346), fill=TRACK, width=1)
    d.text((x0, 370), tr("지시한 동작", "ASKED TO DO") + (tr("  (4개 클래스 밖)", "  (outside the 4 classes)") if outside else ""), font=F(15), fill=MUTED, anchor="lm")
    d.rounded_rectangle((x0, 392, x0 + 12, 424), 4, fill=GREY if outside else HEX[prompt])
    d.text((x0 + 24, 408), prompt, font=fit(d, prompt, x1 - x0 - 24, 30), fill=WHITE, anchor="lm")

    box = (x0, 450, x1, 510)
    cy = (box[1] + box[3]) // 2
    if verdict in ("correct", "wrong"):
        good = verdict == "correct"
        d.rounded_rectangle(box, 12, fill=mix(GOOD if good else BAD, BG, 0.28), outline=GOOD if good else BAD, width=2)
        text = tr("정답", "CORRECT") if good else tr("오답", "WRONG")
        f = F(26, True)
        tw = d.textlength(text, font=f)
        sx = (x0 + x1) / 2 - (tw + 44) / 2
        mark(d, int(sx + 15), cy, 15, good)
        d.text((sx + 44, cy), text, font=f, fill=WHITE, anchor="lm")
    else:
        text = tr("정답 없음 · 학습하지 않은 동작", "no right answer (not trained)") if verdict == "outside" else tr("전환 중 · 채점하지 않음", "changing move - not scored")
        d.rounded_rectangle(box, 12, fill=mix(GREY, BG, 0.35), outline=GREY, width=2)
        d.text(((x0 + x1) / 2, cy), text, font=fit(d, text, x1 - x0 - 20, 17, False, 12), fill="#d5d8de", anchor="mm")
    return bgr(im)


def chip_boxes(n):
    gap = 6
    cw = (W - 48 - gap * (n - 1)) / n
    return [(int(round(24 + k * (cw + gap))), int(round(24 + k * (cw + gap) + cw))) for k in range(n)]


CHIP_Y, CHIP_H = VH + 54, 50


def band(segs, cur, done, title):
    """Bottom: title, running score and one chip per segment (results appear for the first `done` segments)."""
    im = Image.new("RGB", (W, BH), BG2)
    d = ImageDraw.Draw(im)
    d.text((24, 27), "ACCESS DANCE", font=F(19, True), fill=WHITE, anchor="lm")
    d.text((24 + d.textlength("ACCESS DANCE", font=F(19, True)) + 14, 27), title, font=F(15), fill=MUTED, anchor="lm")
    scored = [s for s in segs[:done] if not s["outside"]]
    if scored:
        n = sum(s["correct"] for s in scored)
        d.text((W - 24, 27), tr(f"구간 정답  {n} / {len(scored)}", f"segments correct  {n} / {len(scored)}"), font=F(17, True), fill=WHITE, anchor="rm")
    y0, y1 = CHIP_Y - VH, CHIP_Y - VH + CHIP_H
    for k, (s, (a, b)) in enumerate(zip(segs, chip_boxes(len(segs)))):
        base = GREY if s["outside"] else HEX[s["prompt"]]
        seen = k <= cur or k < done
        d.rounded_rectangle((a, y0, b, y1), 8, fill=rgb(base) if seen else mix(base, BG2, 0.32))
        d.text(((a + b) / 2, (y0 + y1) / 2), short(s["prompt"]), font=fit(d, short(s["prompt"]), b - a - 6, 14, True, 10),
               fill=(WHITE if s["outside"] else "#101216") if seen else mix(WHITE, BG2, 0.45), anchor="mm")
        if k == cur:
            d.rounded_rectangle((a - 3, y0 - 3, b + 3, y1 + 3), 10, outline=WHITE, width=2)
        if k < done:
            cx = (a + b) // 2
            if s["outside"]:
                d.text((cx, y1 + 24), "→ " + short(s["predicted"]), font=F(13), fill=MUTED, anchor="mm")
            else:
                mark(d, cx, y1 + 24, 11, s["correct"])
                if not s["correct"]:
                    d.text((cx, y1 + 48), "→ " + short(s["predicted"]), font=F(13, True), fill=BAD, anchor="mm")
    return bgr(im)


def opening(posture):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((W / 2, 235), "ACCESS DANCE", font=F(72, True), fill=WHITE, anchor="mm")
    d.text((W / 2, 310), tr("상체 동작 인식", "upper-body action recognition"), font=F(30), fill="#d5d8de", anchor="mm")
    f = F(28, True)
    widths = [d.textlength(c, font=f) + 34 for c in C.CLASSES]
    x = (W - sum(widths) - 56 * (len(widths) - 1)) / 2
    for c, w in zip(C.CLASSES, widths):
        d.rounded_rectangle((x, 398, x + 20, 426), 5, fill=HEX[c])
        d.text((x + 34, 412), c, font=f, fill=WHITE, anchor="lm")
        x += w + 56
    who = {"seated": tr("착석 · ", "seated, "), "standing": tr("기립 · ", "standing, ")}.get(posture, "")
    d.text((W / 2, 510), tr(f"처음 보는 테스트 영상 ({who}학습·검증에 쓰지 않음)", f"unseen test video ({who}not used for training or validation)"),
           font=F(22), fill=MUTED, anchor="mm")
    return bgr(im)


def tag(text):
    """Small dark label for the top-left corner of the video (BGR image and its alpha)."""
    f = F(17, True)
    w = int(ImageDraw.Draw(Image.new("RGB", (4, 4))).textlength(text, font=f)) + 28
    im = Image.new("RGBA", (w, 34), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, 33), 9, fill=(0, 0, 0, 165))
    d.text((14, 17), text, font=f, fill=(255, 255, 255, 255), anchor="lm")
    a = np.asarray(im).astype(np.float32)
    return a[:, :, 2::-1], a[:, :, 3:] / 255.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="20261220_B")
    ap.add_argument("--clip", default="B04_test_seated_t1")
    ap.add_argument("--model", default="final")
    ap.add_argument("--out", default="")
    ap.add_argument("--crf", type=int, default=23, help="H.264 quality (higher = smaller file)")
    a = ap.parse_args()
    video = C.ROOT / "data" / "own_recordings" / a.session / f"{a.clip}.mp4"
    res = C.RESULTS / "test" / a.clip
    with (res / "windows.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    centres = np.array([float(r["centre_s"]) for r in rows])
    report = json.loads((res / "test_results.json").read_text(encoding="utf-8"))["models"][a.model]
    by_step = {s["step"]: s for s in report["segments"] + report["outside_class_segments"]}
    steps = [s for s in C.read_labels(a.session) if s["clip"] == a.clip]
    segs = []
    for k, s in enumerate(steps):
        if s["tags"] in ("class", "outside_classes") and k in by_step:
            segs.append(dict(step=k, prompt=s["step_label"], start=s["start_s"], end=s["end_s"], outside=s["tags"] != "class",
                             predicted=by_step[k]["predicted"], correct=bool(by_step[k].get("correct", False))))
    z = np.load(C.KP / a.session / f"{a.clip}.npz", allow_pickle=True)
    t_all, xy = np.asarray(z["frame_time_s"], float), z["image_xy"]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    out_dir = C.RESULTS / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    final = (C.ROOT / a.out) if a.out else out_dir / f"ACCESS_DANCE_demo_{a.clip}.mp4"
    raw = final.with_name(final.stem + "_raw.mp4")
    wr = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (W, H))
    title = tr("상체 동작 인식  ·  ", "upper-body action recognition  ·  ") + " / ".join(C.CLASSES)
    card = opening(steps[0].get("posture", ""))
    for _ in range(3 * FPS):
        wr.write(card)

    boxes = chip_boxes(len(segs))
    cache_panel, cache_band, cache_tag = {}, {}, {}
    canvas = np.zeros((H, W, 3), np.uint8)
    n_out, n_scored, n_wrong, i = 0, 0, 0, 0
    while i < len(t_all):
        t = float(t_all[i])
        k = next((j for j, s in enumerate(segs) if s["start"] <= t < s["end"]), -1)
        if k < 0:                                    # a wait between two prompts: skipped
            if not cap.grab():
                break
            i += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        s = segs[k]
        w = int(np.argmin(np.abs(centres - t)))
        r = rows[w]
        pred = r[f"{a.model}_pred"]
        scored = r["scored"] == "1" and int(r["step"]) == s["step"]
        verdict = "outside" if s["outside"] else "correct" if pred == s["prompt"] else "wrong" if scored else "edge"
        if scored and not s["outside"]:
            n_scored += 1; n_wrong += verdict == "wrong"
        # video with the skeleton
        view = cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA)
        p = xy[i]
        if not np.isnan(p).any():
            pts = (p * [VW, VH]).astype(int)
            for u, v in BONES:
                cv2.line(view, tuple(pts[u]), tuple(pts[v]), (20, 20, 20), 5, cv2.LINE_AA)
            for u, v in BONES:
                cv2.line(view, tuple(pts[u]), tuple(pts[v]), (255, 255, 255), 2, cv2.LINE_AA)
            col = rgb(HEX[pred])[::-1]
            for j in JOINTS:
                cv2.circle(view, tuple(pts[j]), 7, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(view, tuple(pts[j]), 5, col, -1, cv2.LINE_AA)
        if verdict == "wrong":
            cv2.rectangle(view, (4, 4), (VW - 5, VH - 5), rgb(BAD)[::-1], 9)
        sec = int(t)
        if sec not in cache_tag:
            cache_tag[sec] = tag(tr("테스트 영상", "test video") + f"  {sec // 60:02d}:{sec % 60:02d}")
        img, alpha = cache_tag[sec]
        roi = view[16:16 + img.shape[0], 16:16 + img.shape[1]]
        roi[:] = (roi * (1 - alpha) + img * alpha).astype(np.uint8)
        canvas[:VH, :VW] = view
        key = (w, k, verdict)
        if key not in cache_panel:
            cache_panel.clear()
            cache_panel[key] = panel(pred, [float(r[f"{a.model}_p_{c.replace(' ', '')}"]) for c in C.CLASSES], s["prompt"], s["outside"], verdict)
        canvas[:VH, VW:] = cache_panel[key]
        if k not in cache_band:
            cache_band[k] = band(segs, k, k, title)
        canvas[VH:] = cache_band[k]
        x0, x1 = boxes[k]
        cv2.rectangle(canvas, (x0, CHIP_Y + CHIP_H + 8), (x0 + int((x1 - x0) * (t - s["start"]) / (s["end"] - s["start"])), CHIP_Y + CHIP_H + 11), (255, 255, 255), -1)
        wr.write(canvas)
        n_out += 1
        i += 1
    cap.release()
    if n_out:                                        # hold the last picture with the complete score
        canvas[VH:] = band(segs, -1, len(segs), title)
        for _ in range(int(2.5 * FPS)):
            wr.write(canvas)
    wr.release()
    total = (n_out + 3 * FPS + int(2.5 * FPS)) / FPS
    print(f"{len(segs)} segments, {n_out} video frames, {total:.0f} s; frames inside scored class windows: {n_scored}, of them wrong: {n_wrong}")
    if not 60 <= total <= 180:
        print("WARNING: the course asks for a demo of 1 to 3 minutes")
    ff = shutil.which("ffmpeg")
    if not ff:
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ff = None
    if ff and subprocess.run([ff, "-y", "-v", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf),
                              "-movflags", "+faststart", str(final)]).returncode == 0:
        raw.unlink()
        print(f"demo (H.264, {final.stat().st_size / 1e6:.0f} MB):", final)
    else:
        raw.replace(final)
        print(f"demo ({final.stat().st_size / 1e6:.0f} MB, NOT compressed: ffmpeg was not found. Run  pip install imageio-ffmpeg  and run this script again):", final)
