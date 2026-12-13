"""ACCESS DANCE own-recording capture (2026-12-13): a guided webcam recorder for self-filmed sessions.

It walks through a shot list on screen (Korean prompts), counts down, records every clip as its own mp4 and writes
what was asked when (step times), the real time of every frame and the conditions (session, posture, bands, person code).
No pose model runs while a clip is recorded, so the camera keeps its full rate and the same frames can later be given
to every model.  The two 'live' items start the real-time engine (motion_core.live) on the webcam instead.

  python own_capture.py --session A          session A = development data   (run it again to continue where it stopped)
  python own_capture.py --session B          session B = evaluation data, kept unseen and scored once
  python own_capture.py --session A --list   print the list, no camera
  python own_capture.py --session A --only probe,class      only these kinds (check, probe, class, pair, test, live)
  python own_capture.py --session A --from A04               start at this clip

Keys (window):  SPACE start / stop the clip that is being recorded (a stopped take is kept as 'aborted')
                TAB or N  skip to the next clip      BACKSPACE or B  back to the previous clip (record it again:
                the earlier take is kept, the newest complete take is the one marked use=1)      ESC or Q  quit
Output:  <out>/<date>_<session>/<clip>_t<take>.mp4 + .json   clips.csv (every take)   session.json   capture_log.txt
The preview is mirrored like a mirror; the saved frames are NOT mirrored.  Videos stay on this PC (*.mp4 is git-ignored).
Step times are the times of the on-screen prompts (what was asked), not a check of what was done: status 'scripted'.
"""
import argparse
import csv
import json
import os
import platform
import queue
import random
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

TOOL = "own_capture.py v1.4 (2026-12-13)"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # final_project
FONTS = [r"C:\Windows\Fonts\malgunbd.ttf", r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\gulim.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
ROLE = {"A": "development", "B": "evaluation (kept unseen, scored once)"}
TOP, BOT = 190, 40                                       # text panel above / help line below the preview picture (at 720 px)
LIVE_CKPT = HERE / "work" / "opstudy_20261211_v15" / "ckpt" / "FD_seed417" / "final.pt"
LIVE_MODEL = HERE / "pose_landmarker_full.task"


# ------------------------------------------------------------------ shot list
def S(label, sec, ko, en, *tags):
    return {"label": label, "sec": float(sec), "ko": ko, "en": en, "tags": list(tags)}


PROBE_COMMON = [
    S("show_bands", 4, "두 손목을 가슴 앞에 나란히 들어 밴드 보여 주기", "hold both wrists in front of the chest (show the bands)", "calib"),
    S("neutral", 3, "팔을 내리고 가만히", "arms down, hold still", "neutral"),
    S("raise_left", 8, "왼팔만 머리 위로 올렸다 내리기 ×3", "LEFT arm only: raise overhead and lower x3", "raised", "one_arm"),
    S("raise_right", 8, "오른팔만 머리 위로 올렸다 내리기 ×3", "RIGHT arm only: raise overhead and lower x3", "raised", "one_arm"),
    S("raise_both", 8, "두 팔 같이 머리 위로 올렸다 내리기 ×3", "BOTH arms: raise overhead and lower x3", "raised", "two_arms"),
    S("clap_overhead", 8, "머리 위에서 박수 ×3 (사이사이 팔 내리기)", "clap above the head x3 (arms down in between)", "raised", "contact"),
    S("clap_chest", 6, "가슴 앞에서 박수 ×4", "clap in front of the chest x4", "contact"),
    S("arm_cross", 7, "가슴 앞에서 팔을 X자로 교차했다 풀기 ×3", "cross the arms in front of the chest and open x3", "cross"),
    S("reach_side_forward", 8, "두 팔을 옆으로 쭉 → 앞으로 쭉 ×2", "both arms out to the sides, then forward x2", "reach"),
    S("hide_hand", 8, "왼손을 등 뒤로 숨겼다 꺼내기 → 오른손도", "hide the LEFT hand behind the back and bring it out, then the RIGHT", "occlusion"),
    S("behind_head", 6, "두 손을 머리 뒤로 깍지 꼈다 내리기 ×2", "both hands behind the head and down x2", "occlusion", "contact"),
    S("fast_arms", 6, "두 팔을 빠르게 위아래로 흔들기", "swing both arms up and down fast", "fast"),
]
PROBE_END = {
    "standing": [
        S("side_view_raise", 7, "왼쪽으로 돌아서서 두 팔 올렸다 내리기 ×2", "turn 90 deg to your left, raise both arms and lower x2", "side_view", "raised"),
        S("back_view_raise", 7, "뒤돌아서서 두 팔 올렸다 내리기 ×2", "face away from the camera, raise both arms and lower x2", "back_view", "raised"),
        S("turn_slow", 9, "정면에서 팔을 옆으로 벌리고 천천히 한 바퀴", "face front, arms out to the sides, one slow full turn", "turn"),
        S("turn_fast", 6, "빠르게 한 바퀴 → 반대로 한 바퀴", "one fast full turn, then one the other way", "turn", "fast"),
        S("neutral_end", 3, "정면으로 서서 가만히", "face front, hold still", "neutral"),
    ],
    "seated": [
        S("twist_left_raise", 7, "상체만 왼쪽으로 비틀어 두 팔 올렸다 내리기 ×2", "twist the upper body to your left, raise both arms and lower x2", "side_view", "raised"),
        S("twist_right_raise", 7, "상체만 오른쪽으로 비틀어 두 팔 올렸다 내리기 ×2", "twist the upper body to your right, raise both arms and lower x2", "side_view", "raised"),
        S("lean_forward", 6, "상체를 앞으로 숙였다 일어나기 ×2", "lean forward and sit up x2", "lean"),
        S("chair_turn", 10, "의자째 천천히 한 바퀴 (회전이 안 되면 좌우로 기울이기)", "swivel chair: one slow full turn with the chair (otherwise lean far left and right)", "turn"),
        S("neutral_end", 3, "정면으로 앉아 가만히", "face front, hold still", "neutral"),
    ],
    "desk": [
        S("twist_left_raise", 7, "상체만 왼쪽으로 비틀어 두 팔 올렸다 내리기 ×2", "twist the upper body to your left, raise both arms and lower x2", "side_view", "raised"),
        S("twist_right_raise", 7, "상체만 오른쪽으로 비틀어 두 팔 올렸다 내리기 ×2", "twist the upper body to your right, raise both arms and lower x2", "side_view", "raised"),
        S("lean_side", 6, "상체를 좌우로 기울이기 ×2", "lean the upper body left and right x2", "lean"),
        S("neutral_end", 3, "정면으로 앉아 가만히", "face front, hold still", "neutral"),
    ],
}
# course classes (catalog_30.json spelling).  seconds = length of the action part
CLASSES = {
    "Clap": dict(ko="박수 치기", sec=6, how={"seated": "가슴 앞에서 박수를 계속", "standing": "가슴 앞에서 박수를 계속"},
                 en="keep clapping in front of the chest"),
    "Arm Cross": dict(ko="팔 교차하기", sec=6, how={"seated": "양팔을 몸 앞에서 X자로 교차했다 풀기 반복 (손바닥은 안 닿게)",
                                               "standing": "양팔을 몸 앞에서 X자로 교차했다 풀기 반복 (손바닥은 안 닿게)"},
                      en="cross both arms in front of the body and open, repeat (palms do not touch)"),
    "Arm Raise": dict(ko="팔 올리기", sec=9, how={"seated": "2초에 걸쳐 천천히 무릎→머리 위, 빠르게 내리기 ×3",
                                              "standing": "2초에 걸쳐 천천히 허벅지 옆→머리 위, 빠르게 내리기 ×3"},
                      en="raise slowly (2 s) from the lap to overhead, lower quickly x3"),
    "Neutral": dict(ko="중립 자세", sec=6, how={"seated": "목표 동작 없이 편하게", "standing": "목표 동작 없이 편하게"},
                    en="no target action, relaxed"),
}
SPEED = [("normal", "보통 속도", "normal speed"), ("slow_big", "느리게, 크게", "slow and large"),
         ("fast_small", "빠르게, 작게", "fast and small"), ("turned_left", "몸을 왼쪽으로 조금 튼 채", "body turned a little to your left"),
         ("turned_right", "몸을 오른쪽으로 조금 튼 채", "body turned a little to your right")]
VARIANTS = {
    "Clap": SPEED, "Arm Cross": SPEED,
    "Arm Raise": [("both", "두 팔 같이", "both arms"), ("left", "왼팔만", "left arm only"), ("right", "오른팔만", "right arm only"),
                  ("alternate", "좌우 번갈아", "left and right in turn"), ("both_turned", "두 팔 같이, 몸을 조금 튼 채", "both arms, body turned a little")],
    "Neutral": [("hands_on_lap", "두 손을 무릎 위에 두고 가만히", "hands on the lap, still"), ("head_moves", "팔은 내려놓고 고개만 조금 움직이기", "arms down, only the head moves a little"),
                ("shift", "자세를 조금 고쳐 앉기", "shift the sitting position a little"), ("turned_left", "몸을 왼쪽으로 조금 튼 채 가만히", "body turned a little to your left, still"),
                ("turned_right", "몸을 오른쪽으로 조금 튼 채 가만히", "body turned a little to your right, still")],
}
# moves outside the four classes, for the failure / unknown scenes of the test video (catalog spelling)
UNSUPPORTED = [("Side Reach", "팔을 옆으로 쭉 뻗었다 돌아오기", "reach one arm out to the side and back"),
               ("Arm Wave", "팔 웨이브 (어깨→팔꿈치→손목)", "arm wave (shoulder, elbow, wrist)"),
               ("Torso Twist", "상체를 좌우로 비틀기", "twist the upper body left and right")]
POSTURE_KO = {"standing": "기립", "seated": "착석", "desk": "책상 앞 착석"}


def slug(s):
    return s.lower().replace(" ", "")


def clip(cid, kind, posture, title_ko, title_en, ready_ko, ready_en, steps, optional=False, chain=False, bands=True, **extra):
    d = dict(id=cid, kind=kind, posture=posture, title_ko=title_ko, title_en=title_en, ready_ko=ready_ko, ready_en=ready_en,
             steps=steps, optional=optional, chain=chain, bands_expected=bands)
    d.update(extra)
    return d


def test_steps(posture, seed):
    """Continuous test video: each class four times + three moves outside the classes, fixed pseudo-random order."""
    rng = random.Random(seed)
    items = [c for c in CLASSES for _ in range(4)] + [u[0] for u in UNSUPPORTED]
    for _ in range(1000):
        rng.shuffle(items)
        if all(a != b for a, b in zip(items, items[1:])):
            break
    un = {u[0]: u for u in UNSUPPORTED}
    steps = [S("still", 3, "가만히 (곧 시작)", "hold still", "neutral")]
    for i, name in enumerate(items):
        if name in CLASSES:
            c = CLASSES[name]
            sec = 6 if name == "Arm Raise" else 5
            ko = "팔 올리기 (천천히 올리고 빠르게 내리기)" if name == "Arm Raise" else c["ko"]
            steps.append(S(name, sec, ko, f"{name}: {c['en']}", "class"))
        else:
            steps.append(S(name, 5, f"{un[name][1]}", f"{name}: {un[name][2]}", "outside_classes"))
        if i < len(items) - 1:
            steps.append(S("transition", 2.5, "가만히", "hold still", "transition"))
    steps.append(S("still", 3, "가만히 (끝)", "hold still", "neutral"))
    return steps, items


def pair_steps(bpm):
    if bpm and bpm > 0:
        beat = 60.0 / bpm
        return [S("still", 2, "가만히", "hold still", "neutral"),
                S("count_in", 8 * beat, "준비 — 8박을 세고 시작", "count-in: 8 beats", "count_in"),
                S("phrase", 16 * beat, "안무 (8카운트 × 2)", "the phrase (2 x 8 counts)", "phrase"),
                S("still", 2, "가만히", "hold still", "neutral")]
    return [S("still", 2, "가만히", "hold still", "neutral"), S("phrase", 10, "안무 (약 10초)", "the phrase (about 10 s)", "phrase"),
            S("still", 2, "가만히", "hold still", "neutral")]


def build_plan(session, bpm=100, live_seconds=120):
    P = session[0].upper()
    plan = []
    n = [0]

    def cid(name):
        s = f"{P}{n[0]:02d}_{name}"
        n[0] += 1
        return s

    def probe(posture, optional=False, bands=True, name=None):
        steps = [dict(s) for s in PROBE_COMMON] + [dict(s) for s in PROBE_END[posture]]
        if posture != "standing":
            steps[1] = S("neutral", 3, "두 손을 무릎 위에 두고 가만히", "hands on the lap, hold still", "neutral")
        if not bands:
            steps[0] = S("show_wrists", 4, "두 손목을 가슴 앞에 나란히 들기", "hold both wrists in front of the chest", "calib")
        ready = {"standing": ("기립 · 전신(손끝~발)이 보이게", "standing, whole body in view"),
                 "seated": ("의자에 앉기 · 의자와 몸 전체가 보이게", "seated on a chair, chair and whole body in view"),
                 "desk": ("책상 앞에 앉아 상반신만 보이게 (카메라와 약 1 m)", "seated at a desk, upper body only (about 1 m)")}[posture]
        band = (" · 밴드 착용", ", bands on") if bands else (" · 밴드를 빼고", ", bands OFF")
        return clip(cid(name or f"probe_{posture}"), "probe", posture, f"점검 동작 — {POSTURE_KO[posture]}" + ("" if bands else " (밴드 없이)"),
                    f"check routine, {posture}" + ("" if bands else " (no bands)"), ready[0] + band[0], ready[1] + band[1],
                    steps, optional=optional, bands=bands, framing="upper body" if posture == "desk" else "full body")

    def check():
        return clip(cid("check"), "check", "standing", "카메라 확인", "camera check",
                    "카메라에서 3 m쯤 떨어져 전신이 보이게 서기 · 밝게", "stand about 3 m away, whole body in view, well lit",
                    [S("framing", 6, "가운데 서서 두 팔을 머리 위로 뻗기 — 손끝과 발이 화면 안에", "stand in the middle, arms overhead: fingertips and feet inside the frame", "framing"),
                     S("show_bands", 4, "두 손목을 가슴 앞에 나란히 들어 밴드 보여 주기", "hold both wrists in front of the chest (show the bands)", "calib")],
                    framing="full body")

    def pair(posture, k, chain):
        ko = "아는 안무 한 구간 — 기립" if posture == "standing" else "같은 구간의 착석 버전 (본인이 바꾼 대로)"
        en = "a phrase you know, standing" if posture == "standing" else "your own seated version of the same phrase"
        beat = (f" · 박자 {bpm} BPM, 8박 준비 뒤 시작", f", {bpm} BPM, starts after an 8-beat count-in") if bpm else ("", "")
        return clip(cid(f"pair_{posture}_{k}"), "pair", posture, f"{ko} ({k}/2)", f"{en} ({k}/2)",
                    f"{POSTURE_KO[posture]} · 전신이 보이게" + beat[0], f"{posture}, whole body in view" + beat[1],
                    pair_steps(bpm), optional=True, chain=chain, bpm=bpm, framing="full body", pair_id="phrase1")

    def live(posture):
        return clip(cid(f"live_{posture}"), "live", posture, f"실시간 실행 — {POSTURE_KO[posture]} {fmt_dur(live_seconds)}",
                    f"real-time engine, {posture}, {live_seconds} s",
                    "새 창이 뜹니다 · 처음 3초는 정면으로 가만히 · 음악 틀고 자유롭게 (노란 선 = 우리 모델)",
                    "a new window opens; hold still for 3 s, then dance freely (yellow = our model)",
                    [S("free_dance", live_seconds, "자유롭게", "free dance", "free")], bands=False, framing="full body")

    if P == "A":
        plan.append(check())
        plan.append(probe("standing"))
        plan += [pair("standing", 1, True), pair("standing", 2, False)]
        plan.append(probe("seated"))
        order = [(c, v) for v in range(5) for c in CLASSES]
        for i, (c, v) in enumerate(order):
            key, vko, ven = VARIANTS[c][v]
            C = CLASSES[c]
            steps = [S("still", 2, "가만히", "hold still", "neutral"),
                     S(c, C["sec"], f"{C['ko']} — {vko}", f"{c}: {ven}", "class"),
                     S("still", 2, "가만히", "hold still", "neutral")]
            plan.append(clip(cid(f"{slug(c)}_{key}"), "class", "seated", f"{C['ko']} ({c}) {v + 1}/5 — {vko}", f"{c} {v + 1}/5: {ven}",
                             "착석 · " + C["how"]["seated"], "seated: " + C["en"], steps, chain=i < len(order) - 1,
                             label=c, variant=key, framing="full body"))
        plan += [pair("seated", 1, True), pair("seated", 2, False)]
        plan.append(probe("desk", optional=True))
        plan.append(live("seated"))
        plan.append(probe("standing", optional=True, bands=False, name="probe_standing_noband"))
        plan.append(live("standing"))
    elif P == "B":
        plan.append(check())
        plan.append(probe("standing"))
        for posture, optional in (("standing", True), ("seated", False)):
            if posture == "seated":
                plan.append(probe("seated"))
            steps, order = test_steps(posture, seed=20261213 + (0 if posture == "seated" else 1))
            plan.append(clip(cid(f"test_{posture}"), "test", posture, f"시험 영상 — {POSTURE_KO[posture]} (화면 지시대로 연속)",
                             f"test video, {posture} (follow the prompts)",
                             f"{POSTURE_KO[posture]} · 전신이 보이게 · 틀려도 멈추지 말고 계속", f"{posture}, whole body in view; keep going after a mistake",
                             steps, optional=optional, order=order, framing="full body"))
    else:
        raise SystemExit("session must start with A or B")
    for c in plan:
        c["total"] = round(sum(s["sec"] for s in c["steps"]), 2)
    return plan


def fmt_dur(sec):
    sec = int(round(sec))
    return f"{sec // 60}분 {sec % 60:02d}초" if sec >= 60 else f"{sec}초"


def print_plan(plan):
    req = [c for c in plan if not c["optional"] and c["kind"] != "check"]
    opt = [c for c in plan if c["optional"]]
    for c in plan:
        print(f"  {c['id']:<34} {'선택' if c['optional'] else '    '} {fmt_dur(c['total']):>9}  {c['title_ko']}")
    print(f"필수 {len(req)}개 {fmt_dur(sum(c['total'] for c in req))} · 선택 {len(opt)}개 {fmt_dur(sum(c['total'] for c in opt))} (카메라 확인 제외)")


# ------------------------------------------------------------------ helpers
class Clock:
    """Wall clock; scale > 1 only in the self-test (time runs faster)."""
    def __init__(self, scale=1.0):
        self.scale, self.t0 = float(scale), time.perf_counter()

    def now(self):
        return (time.perf_counter() - self.t0) * self.scale

    def sleep(self, dt):
        if dt > 0:
            time.sleep(dt / self.scale)


class Beeper:
    """Non-blocking beeps on Windows (winsound.Beep blocks, so it runs in its own thread). Silent elsewhere."""
    def __init__(self, on=True):
        self.ok, self.q = False, queue.Queue()
        if on and os.name == "nt":
            try:
                import winsound
                self.ws, self.ok = winsound, True
                threading.Thread(target=self._run, daemon=True).start()
            except Exception:
                self.ok = False

    def _run(self):
        while True:
            f, ms = self.q.get()
            try:
                self.ws.Beep(int(f), int(ms))
            except Exception:
                pass

    def beep(self, f=880, ms=90):
        if self.ok and self.q.qsize() < 3:
            self.q.put((f, ms))


class Voice:
    """Optional spoken prompts (--voice): the Windows speech engine in a hidden PowerShell process.  Text goes over as
    base64 so no code page is involved.  Any failure just leaves it silent.  Not tested on the target PC."""
    PS = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "try { $s.SelectVoiceByHints('NotSet', 'NotSet', 0, [System.Globalization.CultureInfo]'ko-KR') } catch { }; $s.Rate = 1; "
          "while ($true) { $l = [Console]::In.ReadLine(); if ($l -eq $null) { break }; "
          "try { $t = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String($l)); "
          "$s.SpeakAsyncCancelAll(); [void]$s.SpeakAsync($t) } catch { } }")

    def __init__(self, on):
        self.p = None
        if on and os.name == "nt":
            try:
                self.p = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", self.PS],
                                          stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                self.p = None

    @staticmethod
    def text(ko):
        for a_, b_ in (("×2", " 두 번"), ("×3", " 세 번"), ("×4", " 네 번"), ("→", ", 그다음 "), ("—", ", "), ("(", ", "), (")", ""), ("·", ", ")):
            ko = ko.replace(a_, b_)
        return ko

    def say(self, ko):
        if self.p is None or self.p.poll() is not None:
            return
        try:
            import base64
            self.p.stdin.write(base64.b64encode(self.text(ko).encode("utf-8")) + b"\n")
            self.p.stdin.flush()
        except Exception:
            self.p = None

    def close(self):
        try:
            if self.p is not None:
                self.p.stdin.close()
        except Exception:
            pass


class FakeCam:
    """Self-test only: a video file that behaves like a camera (paced by the clock, loops, resized)."""
    def __init__(self, cv2, path, size, fps, clock):
        self.cv2, self.path, self.size, self.fps, self.clock = cv2, str(path), tuple(size), float(fps), clock
        self.cap, self.next, self.count = cv2.VideoCapture(self.path), None, 0

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, prop):                                 # only CAP_PROP_POS_MSEC is asked: a perfect device clock
        return self.count * 1000.0 / self.fps

    def read(self):
        if self.next is None:
            self.next = self.clock.now()
        self.next += 1.0 / self.fps
        self.clock.sleep(self.next - self.clock.now())
        ok, f = self.cap.read()
        if not ok:
            self.cap.release()
            self.cap = self.cv2.VideoCapture(self.path)
            ok, f = self.cap.read()
            if not ok:
                return False, None
        if (f.shape[1], f.shape[0]) != self.size:
            f = self.cv2.resize(f, self.size)
        self.count += 1
        return True, f

    def release(self):
        self.cap.release()


def standard_fps(measured):
    """Cameras run at standard rates; a short measurement is a few per cent off when frames arrive in bursts
    (PC check 2026-12-13: MSMF delivered 2-3 frames at a time, 28.8 measured for a 30 fps stream).  Within 6 % of a
    standard rate -> that rate, so the saved video plays at the real speed."""
    near = min((15, 20, 24, 25, 30, 50, 60), key=lambda s: abs(measured - s) / s)
    if abs(measured - near) / near <= 0.06:
        return float(near)
    return min(120.0, max(5.0, round(float(measured), 2)))


def fourcc_text(v):
    v = int(v)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else str(v)


def try_camera(cv2, index, name, api, w, h, fps, warm=12, frames=45):
    """Opens one camera setting and times it.  Returns (cap, info) or (None, None); the caller owns cap."""
    cap = cv2.VideoCapture(index, api)
    if not cap.isOpened():
        cap.release()
        return None, None
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")
    cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_FOURCC, mjpg)
    ts, frame = [], None
    t_end = time.perf_counter() + 15.0
    for i in range(warm + frames):
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            if i >= warm:
                ts.append(time.perf_counter())
        if time.perf_counter() > t_end:
            break
    if frame is None or len(ts) < 8:
        cap.release()
        return None, None
    rate = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)
    info = dict(index=index, backend=name, fourcc=fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)), asked=[w, h, fps],
                size=[int(frame.shape[1]), int(frame.shape[0])], measured_fps=round(rate, 2), brightness=round(float(frame.mean()), 1))
    return cap, info


def open_camera(cv2, a, clock, say):
    """Opens the webcam and measures its real frame rate.  Returns (cap, info).
    Only ONE handle is ever open: on Windows a second open of the same camera stops the first one (2026-12-13 fix)."""
    if a.fake_camera:
        cap = FakeCam(cv2, a.fake_camera, (a.width, a.height), a.fps, clock)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {a.fake_camera}")
        return cap, dict(index=None, backend="FILE(self-test)", fourcc="", asked=[a.width, a.height, a.fps], size=[a.width, a.height],
                         measured_fps=float(a.fps), source=str(a.fake_camera))
    apis = {"dshow": [("DSHOW", cv2.CAP_DSHOW)], "msmf": [("MSMF", cv2.CAP_MSMF)], "any": [("ANY", cv2.CAP_ANY)]}
    small = [(640, 480)] if (a.width, a.height) != (640, 480) else []
    if a.backend != "auto":
        plan = [(n, p, w, h) for n, p in apis[a.backend] for w, h in [(a.width, a.height)] + small]
    elif os.name == "nt":
        plan = [("DSHOW", cv2.CAP_DSHOW, a.width, a.height)] + [("DSHOW", cv2.CAP_DSHOW, w, h) for w, h in small] + \
               [("MSMF", cv2.CAP_MSMF, a.width, a.height), ("ANY", cv2.CAP_ANY, a.width, a.height)]
    else:
        plan = [("ANY", cv2.CAP_ANY, w, h) for w, h in [(a.width, a.height)] + small]
    tried = []
    for name, api, w, h in plan:
        if name == "ANY" and tried:                                # something already opened: no need for the catch-all
            continue
        cap, info = try_camera(cv2, a.camera, name, api, w, h, a.fps)
        if cap is None:
            continue
        say(f"카메라 {a.camera} [{name} {info['fourcc']}] {info['size'][0]}x{info['size'][1]}  실제 {info['measured_fps']:.1f} fps "
            f"(요청 {w}x{h} {a.fps:g} fps) · 화면 밝기 {info['brightness']:.0f}/255")
        if info["measured_fps"] >= 0.8 * a.fps:
            if name.lower() in apis and (w, h) == (a.width, a.height):
                a.backend = name.lower()                           # next time (after a real-time run) open this one directly
            return cap, info
        tried.append((name, api, w, h, info))
        cap.release()                                              # close before the next try (never two handles)
        time.sleep(0.5)
    if not tried:
        raise SystemExit(f"카메라 {a.camera}을(를) 열 수 없습니다. 다른 프로그램(Zoom, 브라우저, Studio)이 카메라를 쓰고 있으면 닫고, "
                         f"그래도 안 되면 -Camera 1 로 다시 실행해 보세요.")
    best = tried[0]                                                # the asked setting, unless another one is clearly faster
    for t in tried[1:]:
        if t[4]["measured_fps"] > best[4]["measured_fps"] + 3:
            best = t
    name, api, w, h, _ = best
    cap, info = try_camera(cv2, a.camera, name, api, w, h, a.fps, warm=8, frames=16)
    if cap is None:
        raise SystemExit("카메라를 다시 열지 못했습니다. 같은 명령을 한 번 더 실행해 보세요.")
    say(f"주의: 프레임 속도가 낮습니다({info['measured_fps']:.1f} fps, 목표 {a.fps:g}; 화면 밝기 {info['brightness']:.0f}/255). "
        f"어두운 방이거나 카메라 연결 방식 때문일 수 있습니다. 이 속도로 계속 진행합니다: [{name}] {info['size'][0]}x{info['size'][1]}")
    return cap, info


class Grabber(threading.Thread):
    """Reads the camera in its own thread, so a slow window never drops recorded frames."""
    def __init__(self, cv2, cap, clock, rotate=0):
        super().__init__(daemon=True)
        self.cv2, self.cap, self.clock = cv2, cap, clock
        self.rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(int(rotate))
        self.lock = threading.Lock()
        self.latest, self.n, self.rec, self.halt, self.dead, self.fail = None, 0, None, False, False, 0

    def run(self):
        while not self.halt:
            ok, f = self.cap.read()
            t = self.clock.now()
            if not ok or f is None:
                self.fail += 1
                if self.fail > 60:
                    self.dead = True
                    return
                time.sleep(0.005)
                continue
            self.fail = 0
            if self.rot is not None:
                f = self.cv2.rotate(f, self.rot)
            with self.lock:
                self.latest, self.n = (f, t), self.n + 1
                if self.rec is not None:
                    self.rec["writer"].write(f)
                    self.rec["times"].append(t)
                    try:                                   # the driver's own time stamp of this frame, if it gives one
                        self.rec["device_ms"].append(float(self.cap.get(self.cv2.CAP_PROP_POS_MSEC)))
                    except Exception:
                        pass

    def get(self):
        with self.lock:
            return (self.latest, self.n)

    def start_rec(self, path, fps, size):
        w = self.cv2.VideoWriter(str(path), self.cv2.VideoWriter_fourcc(*"mp4v"), float(fps), tuple(size))
        if not w.isOpened():
            raise RuntimeError(f"cannot write {path}")
        with self.lock:
            self.rec = {"writer": w, "times": [], "device_ms": [], "path": Path(path)}

    def stop_rec(self):
        with self.lock:
            r, self.rec = self.rec, None
        if r is not None:
            r["writer"].release()
        return r

    def stop(self):
        self.halt = True
        self.join(timeout=3)
        self.stop_rec()


class Painter:
    """Preview drawing. Korean text through Pillow + a Windows font; plain English with OpenCV if that is not available."""
    def __init__(self, cv2, w, h, ascii_only=False):
        self.cv2, self.w, self.h, self.s = cv2, int(w), int(h), h / 720.0
        self.cache, self.fonts, self.pil, self.font_path = {}, {}, False, None
        if not ascii_only:
            try:
                from PIL import Image, ImageDraw, ImageFont
                self.Image, self.ImageDraw, self.ImageFont = Image, ImageDraw, ImageFont
                self.font_path = next((p for p in FONTS if Path(p).is_file()), None)
                if self.font_path:
                    ImageFont.truetype(self.font_path, 20)
                    self.pil = True
            except Exception:
                self.pil = False

    def font(self, px):
        px = max(12, int(px))
        if px not in self.fonts:
            self.fonts[px] = self.ImageFont.truetype(self.font_path, px)
        return self.fonts[px]

    def width(self, font, text):
        try:
            return font.getlength(text)
        except AttributeError:                           # Pillow < 8
            return font.getsize(text)[0]

    def fit(self, text, px, max_w):
        px = int(px * self.s)
        while px > 18 and self.width(self.font(px), text) > max_w:
            px -= 2
        return self.font(px)

    def panel(self, key, lines, help_line):
        """Text panel above the picture (up to three lines) and the help line below it: drawn once per key, then reused.
        lines: [(korean, english, pixel size at 720, rgb)]; help_line: (korean, english).  Returns (top, bottom) as BGR images."""
        if key in self.cache:
            return self.cache[key]
        if len(self.cache) > 64:
            self.cache.clear()
        cv2 = self.cv2
        top_h, bot_h, m = int(TOP * self.s), int(BOT * self.s), int(18 * self.s)
        if self.pil:
            img = self.Image.new("RGB", (self.w, top_h), (26, 26, 30))
            d = self.ImageDraw.Draw(img)
            y = int(8 * self.s)
            for (ko, en, px, col) in lines:
                d.text((m, y), ko, font=self.fit(ko, px, self.w - 2 * m), fill=tuple(col))
                y += int(px * self.s * 1.28)
            top = np.asarray(img)[:, :, ::-1].copy()
            img = self.Image.new("RGB", (self.w, bot_h), (26, 26, 30))
            self.ImageDraw.Draw(img).text((m, int(7 * self.s)), help_line[0], font=self.fit(help_line[0], 22, self.w - 2 * m), fill=(230, 230, 230))
            bot = np.asarray(img)[:, :, ::-1].copy()
        else:
            top = np.full((top_h, self.w, 3), (30, 26, 26), np.uint8)
            y = int(8 * self.s)
            for (ko, en, px, col) in lines:
                sc = px / 34.0 * self.s
                while sc > 0.4 and cv2.getTextSize(en, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)[0][0] > self.w - 2 * m:
                    sc -= 0.05
                cv2.putText(top, en, (m, y + int(px * self.s * 0.9)), cv2.FONT_HERSHEY_SIMPLEX, sc, tuple(int(c) for c in col[::-1]), 2, cv2.LINE_AA)
                y += int(px * self.s * 1.28)
            bot = np.full((bot_h, self.w, 3), (30, 26, 26), np.uint8)
            cv2.putText(bot, help_line[1], (m, int(bot_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * self.s, (230, 230, 230), 1, cv2.LINE_AA)
        self.cache[key] = (top, bot)
        return self.cache[key]


def read_takes(folder):
    """All take records in a session folder: {clip id: [record, ...]} sorted by take number."""
    out = {}
    for p in sorted(Path(folder).glob("*_t[0-9]*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "clip" in d and "take" in d:
            out.setdefault(d["clip"], []).append(d)
    for k in out:
        out[k].sort(key=lambda d: d["take"])
    return out


def write_index(folder, plan, meta):
    takes = read_takes(folder)
    rows = []
    for c in plan:
        done = [d for d in takes.get(c["id"], []) if d.get("status") == "complete"]
        use = done[-1]["take"] if done else None
        for d in takes.get(c["id"], []):
            rows.append(dict(session=meta["session"], role=meta["role"], clip=d["clip"], take=d["take"], use=int(d["take"] == use),
                             kind=d.get("kind"), posture=d.get("posture"), framing=d.get("framing", ""), label=d.get("label", ""),
                             variant=d.get("variant", ""), bands_worn=d.get("bands", {}).get("worn", ""), file=d.get("file", ""),
                             frames=d.get("frames", ""), duration_s=d.get("duration_s", ""), fps=d.get("fps_recorded", ""),
                             longest_gap_ms=d.get("longest_gap_ms", ""), status=d.get("status"), started_at=d.get("started_at", "")))
    with open(Path(folder) / "clips.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["session", "clip", "take"])
        w.writeheader()
        w.writerows(rows)
    info = dict(meta)
    info["updated_at"] = datetime.now().isoformat(timespec="seconds")
    info["clips"] = [dict(id=c["id"], kind=c["kind"], posture=c["posture"], optional=c["optional"], planned_s=c["total"],
                          complete_takes=sum(1 for d in takes.get(c["id"], []) if d.get("status") == "complete")) for c in plan]
    (Path(folder) / "session.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return takes


def next_take(folder, cid):
    k = 1
    while any(Path(folder).glob(f"{cid}_t{k}.*")):
        k += 1
    return k


def schedule(steps):
    out, t = [], 0.0
    for s in steps:
        out.append(dict(label=s["label"], start=round(t, 3), end=round(t + s["sec"], 3), ko=s["ko"], en=s["en"], tags=s["tags"]))
        t += s["sec"]
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True, help="A (development) or B (evaluation, kept unseen)")
    ap.add_argument("--out", default=str(ROOT / "data" / "own_recordings"))
    ap.add_argument("--date", default="", help="YYYYMMDD of the session folder to continue (default: today)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "any"])
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="camera mounted sideways")
    ap.add_argument("--person", default="P01", help="participant code (no names)")
    ap.add_argument("--left-band", default="", help="colour of the band on the LEFT wrist, e.g. blue")
    ap.add_argument("--right-band", default="", help="colour of the band on the RIGHT wrist, e.g. green")
    ap.add_argument("--only", default="", help="comma list of kinds: check, probe, class, pair, test, live")
    ap.add_argument("--from", dest="start", default="", help="start at this clip id (prefix)")
    ap.add_argument("--bpm", type=float, default=100, help="metronome of the 'pair' clips (0 = none)")
    ap.add_argument("--countdown", type=float, default=8, help="seconds between SPACE and the start (time to walk to your place)")
    ap.add_argument("--rest", type=float, default=5, help="pause before the next clip of a chain starts by itself")
    ap.add_argument("--no-mirror", action="store_true", help="preview not mirrored")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--voice", action="store_true", help="also speak the prompts (Windows speech engine; untested, drop it if it misbehaves)")
    ap.add_argument("--ascii", action="store_true", help="English prompts (if Korean text does not show)")
    ap.add_argument("--live-seconds", type=int, default=120)
    ap.add_argument("--live-ckpt", default=str(LIVE_CKPT))
    ap.add_argument("--live-kind", default="", help="net kind of --live-ckpt (default: arch.json next to it, else FD)")
    ap.add_argument("--live-device", default="cuda")
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--list", action="store_true")
    # self-test
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--auto", action="store_true", help="self-test: SPACE is pressed automatically")
    ap.add_argument("--keys", default="", help="self-test: comma list (space, n, b, q, pause, abort:<s>)")
    ap.add_argument("--fake-camera", default="", help="self-test: a video file used as the camera")
    ap.add_argument("--time-scale", type=float, default=1.0, help="self-test: time runs this much faster")
    ap.add_argument("--debug-shots", default="", help="self-test: save preview images here")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    plan = build_plan(a.session, bpm=a.bpm, live_seconds=a.live_seconds)
    kinds = [k for k in a.only.replace(",", " ").split() if k]          # "probe,class" or "probe class" (PowerShell joins a list with spaces)
    if kinds:
        plan = [c for c in plan if c["kind"] in kinds]
    if a.skip_live:
        plan = [c for c in plan if c["kind"] != "live"]
    if a.list:
        print_plan(plan)
        return 0
    if not plan:
        raise SystemExit("nothing to record with these options")
    a.live_ckpt = str(Path(a.live_ckpt).resolve())                          # the engine is started from the project folder: no relative path
    if any(c["kind"] == "live" for c in plan):                              # a wrong model path should stop here, not after twenty clips
        for what, f in (("--live-ckpt", Path(a.live_ckpt)), ("pose_landmarker_full.task", LIVE_MODEL)):
            if not f.is_file():
                raise SystemExit(f"실시간 실행에 쓸 파일이 없습니다 ({what}): {f}\n"
                                 "  경로를 고치거나, 실시간 실행을 빼고 찍으려면 -SkipLive (--skip-live) 를 붙이세요.")

    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # known cure for a very slow MSMF camera start
    import cv2
    clock = Clock(a.time_scale)
    date = a.date or datetime.now().strftime("%Y%m%d")
    folder = Path(a.out) / f"{date}_{a.session}"
    folder.mkdir(parents=True, exist_ok=True)
    logf = open(folder / "capture_log.txt", "a", encoding="utf-8")

    def say(msg):
        print(msg, flush=True)
        logf.write(f"{datetime.now().isoformat(timespec='seconds')}  {msg}\n")
        logf.flush()

    say(f"=== {TOOL}  묶음 {a.session} ({ROLE.get(a.session[0].upper(), '')})  폴더 {folder}")
    beeper = Beeper(not a.no_sound)
    voice = Voice(a.voice and not a.no_sound)
    cap, cam = open_camera(cv2, a, clock, say)
    grab = Grabber(cv2, cap, clock, a.rotate)
    grab.start()
    t_wait = time.perf_counter()
    while grab.get()[0] is None and time.perf_counter() - t_wait < 10 and not grab.dead:
        time.sleep(0.01)
    if grab.get()[0] is None:
        raise SystemExit("카메라에서 영상이 오지 않습니다.")
    fw = fh = dw = dh = 0
    sc, painter = 1.0, None

    def geometry():
        """Frame size -> preview size (720 px high at most) and the text painter."""
        nonlocal fw, fh, sc, dw, dh, painter
        h, w = grab.get()[0][0].shape[:2]
        if (w, h) != (fw, fh):
            fw, fh = int(w), int(h)
            sc = min(1280 / fw, 720 / fh)
            dw, dh = int(round(fw * sc)), int(round(fh * sc))
            painter = Painter(cv2, dw, dh, a.ascii)

    geometry()
    if not painter.pil and not a.ascii:
        say("참고: 한글 글꼴을 쓸 수 없어 화면 안내가 영어로 나옵니다.")
    if cam.get("brightness", 255) < 55:
        say(f"주의: 화면이 어둡습니다(밝기 {cam['brightness']}). 조명을 켜고 창문을 등지지 않게 서 주세요.")
    meta = dict(tool=TOOL, session=a.session, role=ROLE.get(a.session[0].upper(), ""), person=a.person,
                bands=dict(left=a.left_band or "not given", right=a.right_band or "not given"), camera=cam,
                frame_size=[fw, fh], rotate=a.rotate, source_type="own_recording", rights="self-filmed", consent=True,
                allowed_use="research", preview_mirrored=not a.no_mirror, saved_mirrored=False, machine=platform.platform(),
                created_at=datetime.now().isoformat(timespec="seconds"),
                note="step times are prompt times (what was asked), status 'scripted'; no face or identity data is derived")
    takes = write_index(folder, plan, meta)
    win = "ACCESS DANCE capture"

    def open_window():
        """A resizable window, made as large as the screen allows so the prompts can be read from a few metres away."""
        if a.no_window:
            return
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_KEEPRATIO", 0))
        ww, wh = dw, dh + int(TOP * painter.s) + int(BOT * painter.s)
        try:
            if os.name == "nt":
                import ctypes
                u = ctypes.windll.user32
                k = min(0.97 * u.GetSystemMetrics(0) / ww, 0.86 * u.GetSystemMetrics(1) / wh)
                if k < 1.0 or k > 1.05:
                    ww, wh = int(ww * k), int(wh * k)
        except Exception:
            pass
        cv2.resizeWindow(win, ww, wh)
        try:
            cv2.moveWindow(win, 0, 0)
        except Exception:
            pass

    open_window()
    shots = Path(a.debug_shots) if a.debug_shots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
    script = [k.strip() for k in a.keys.split(",") if k.strip()]
    abort_at = [None]

    def done_count(c):
        return sum(1 for d in takes.get(c["id"], []) if d.get("status") == "complete")

    cursor = 0
    if a.start:
        hit = [i for i, c in enumerate(plan) if c["id"].lower().startswith(a.start.lower())]
        if not hit:
            raise SystemExit(f"no clip starts with {a.start}")
        cursor = hit[0]
    else:
        while cursor < len(plan) and (done_count(plan[cursor]) > 0 or (plan[cursor]["optional"] and any(done_count(c) for c in plan[cursor + 1:]))):
            cursor += 1
        if cursor > 0:
            say(f"이어서 진행: 앞의 {cursor}개는 끝났거나 건너뛴 것이라 {plan[cursor]['id'] if cursor < len(plan) else '끝'}부터 시작합니다 (Backspace로 이전 것을 다시 찍을 수 있음)")

    mode, t_mode, auto_count, rec, last_n, last_key_t, shot_i = "wait", clock.now(), False, None, -1, clock.now(), 0
    last_step, last_sec, last_beat = -1, None, -1
    quit_flag = False
    state_key_prev = None
    shown = gone = 0
    band_note = None                                         # result of the band colour check, shown on the waiting screen

    BAND_KO = {"not_found": "밴드를 찾지 못했습니다. 색 이름이 맞는지, '밴드 보여 주기' 때 두 손목이 화면에 보였는지, 너무 어둡지 않은지 확인하세요.",
               "few_frames": "두 밴드가 나란히 잡힌 장면이 적습니다. 같은 색 옷 앞에 밴드가 있었거나 밴드가 가려졌을 수 있습니다.",
               "low_found": "배운 색으로도 밴드가 자주 잡히지 않습니다(조명이 어둡거나 밴드가 번들거림).",
               "clutter": "화면에 같은 색이 많습니다(옷?). 상의나 밴드 색을 바꾸세요.",
               "too_large": "같은 색의 큰 영역이 있습니다(옷·큰 물건). 그 앞에서는 밴드를 놓칩니다.",
               "size_ratio": "두 밴드의 크기가 크게 다르게 보입니다. 한쪽은 밴드가 아닌 다른 물체일 수 있습니다.",
               "skin_like": "밴드 색이 피부색과 비슷합니다. 초록·파랑·하늘·보라 밴드가 안전합니다.",
               "order": "왼쪽·오른쪽 색이 반대로 입력된 것 같습니다. -LeftBand 는 본인 왼손목의 밴드 색입니다(미리보기 화면은 거울처럼 뒤집혀 보입니다).",
               "same_colour": "두 밴드 색이 같습니다. 좌우를 구별할 수 없습니다.",
               "too_close": "두 밴드 색이 서로 너무 비슷합니다. 확실히 다른 두 색을 쓰세요."}

    def band_check(record, path):
        """After the camera check clip: can the two wrist bands be told apart from clothes and background?  (band_ref.py, no pose
        model.)  It only reports; the session goes on whatever the answer is."""
        nonlocal band_note
        try:
            import band_ref as BR
            ok_, items, det = BR.quick_check(record, path, cv2=cv2)
        except SystemExit as e:                              # e.g. a colour name that cannot be used
            say(f"  밴드 색 확인: {e}")
            band_note = ("밴드 색 이름을 확인하세요 (검은 창의 안내)", "check the band colour names (see the console)", RED)
            return
        except Exception as e:
            say(f"  밴드 색 확인을 하지 못했습니다 ({type(e).__name__}: {e}). 촬영은 그대로 계속할 수 있습니다.")
            return
        if ok_ is None:
            say("  밴드 색 확인: 밴드 색을 입력하지 않아 건너뜁니다 (-LeftBand / -RightBand 로 두 색을 알려 주면 여기서 미리 검사합니다).")
            return
        if ok_:
            say(f"  밴드 색 확인: 정상 — 왼쪽 {det['left']['colour']}, 오른쪽 {det['right']['colour']} "
                f"(두 밴드가 나란히 잡힌 장면 {det['left']['frames']}/{det['left']['of']})")
            band_note = ("밴드 색 확인: 정상", "bands: ok", GREEN)
            return
        say("  밴드 색 확인: 문제가 있습니다. 이대로 찍으면 손목 기준(밴드 위치)을 믿을 수 없게 됩니다.")
        for it in items:
            who = {"left": "왼쪽 밴드: ", "right": "오른쪽 밴드: "}.get(it["side"], "")
            say(f"    - {who}{BAND_KO.get(it['code'], it['text'])}")
        say("    고친 뒤 Backspace → 스페이스로 '카메라 확인'을 다시 찍으면 다시 검사합니다. 그대로 진행해도 녹화는 됩니다.")
        band_note = ("밴드 색 문제 — 검은 창의 안내를 보세요 (Backspace: 카메라 확인 다시)", "band colour problem - see the console (BACKSPACE: redo the check)", RED)
        beeper.beep(440, 350)

    def start_clip(c):
        nonlocal rec, last_step, last_beat
        k = next_take(folder, c["id"])
        path = folder / f"{c['id']}_t{k}.mp4"
        wfps = standard_fps(cam["measured_fps"])
        t0 = clock.now()                                     # before the writer exists, so no frame time is negative
        grab.start_rec(path, wfps, (fw, fh))
        rec = dict(clip=c, take=k, path=path, t0=t0, wfps=wfps, sched=schedule(c["steps"]), started=datetime.now().isoformat(timespec="seconds"), beats=[])
        if c.get("bpm"):
            b0 = rec["sched"][1]["start"]
            rec["beat_times"] = [round(b0 + i * 60.0 / c["bpm"], 4) for i in range(24)]
        last_step, last_beat = -1, -1
        rec["spoken"] = {0}
        beeper.beep(1320, 180)
        say(f"녹화 시작: {path.name}  ({c['title_ko']})")

    def finish_clip(status):
        nonlocal rec, takes, band_note
        r = grab.stop_rec()
        c = rec["clip"]
        ts = np.asarray(r["times"], float) - rec["t0"] if r and r["times"] else np.zeros(0)
        gaps = np.diff(ts) * 1000 if len(ts) > 1 else np.zeros(0)
        dur = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
        fps = (len(ts) - 1) / dur if dur > 0 else 0.0
        el = clock.now() - rec["t0"]
        dev_ms = np.asarray(r.get("device_ms", []) if r else [], float)
        dev_ok = len(dev_ms) == len(ts) and len(ts) > 2 and bool(np.all(np.diff(dev_ms) > 0)) and abs((dev_ms[-1] - dev_ms[0]) / 1000 - dur) < 0.25 * max(dur, 1e-6)
        d = dict(clip=c["id"], take=rec["take"], kind=c["kind"], session=a.session, role=meta["role"], posture=c["posture"],
                 framing=c.get("framing", ""), title=c["title_ko"], status=status, file=rec["path"].name,
                 bands=dict(worn=bool(c["bands_expected"]), left=meta["bands"]["left"], right=meta["bands"]["right"]),
                 person=a.person, source_type="own_recording", rights="self-filmed", consent=True, allowed_use="research",
                 size=[fw, fh], camera=cam, writer_fps=rec["wfps"], frames=int(len(ts)), duration_s=round(dur, 3),
                 fps_recorded=round(fps, 3), longest_gap_ms=round(float(gaps.max()), 1) if len(gaps) else None,
                 gaps_over_1p5x=int((gaps > 1.5 * np.median(gaps)).sum()) if len(gaps) else 0,
                 steps=[s for s in rec["sched"] if s["start"] < el] if status != "complete" else rec["sched"],
                 labels_status="scripted (prompt times; what was asked, not a check of what was done)",
                 elapsed_s=round(float(el), 3), t=[round(float(x), 4) for x in ts],
                 t_device=[round(float(x - dev_ms[0]) / 1000 + float(ts[0]), 4) for x in dev_ms] if dev_ok else None,
                 time_note="t = when each frame ARRIVED (frames can arrive in bursts); t_device = the camera driver's time stamps, "
                           "shifted to start at t[0], when the driver gives usable ones (else null); the video file plays at writer_fps",
                 started_at=rec["started"], preview_mirrored=not a.no_mirror, saved_mirrored=False,
                 time_scale=a.time_scale, tool=TOOL)
        for k in ("label", "variant", "pair_id", "bpm", "order"):
            if k in c:
                d[k] = c[k]
        if "beat_times" in rec:
            d["beat_times"] = rec["beat_times"]
        (folder / f"{c['id']}_t{rec['take']}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        takes = write_index(folder, plan, meta)
        ok = status == "complete"
        say(f"{'저장' if ok else '중단(보관)'}: {rec['path'].name}  {len(ts)}프레임 {dur:.1f}초 {fps:.1f} fps" +
            (f"  가장 긴 끊김 {gaps.max():.0f} ms" if len(gaps) else ""))
        if ok and c["kind"] == "check" and c["bands_expected"]:
            band_check(d, rec["path"])
        elif ok:
            band_note = None
        if ok and len(gaps) and (fps < 0.85 * cam["measured_fps"] or gaps.max() > 250):
            say("  주의: 프레임이 끊겼습니다. 이 클립은 다시 찍는 편이 좋습니다 (Backspace → 스페이스).")
        beeper.beep(660, 120)
        rec = None
        return ok

    def run_live(c):
        """Releases the camera, runs the real-time engine on the webcam in its own window, then takes the camera back."""
        nonlocal grab, cap, cam, takes
        say(f"실시간 실행 시작: {c['title_ko']} — 새 창이 뜰 때까지 5~15초 걸립니다. 일찍 끝내려면 그 창에서 Q.")
        grab.stop()
        cap.release()
        if not a.no_window:
            cv2.destroyWindow(win)
            cv2.waitKey(1)
        out = ROOT / "data" / "live_sessions" / f"webcam_{date}_{a.session}_{c['posture']}"
        before = {p.name for p in out.iterdir()} if out.is_dir() else set()
        frames = int(a.live_seconds * 30)
        if a.fake_camera:
            src = ["--source", str(Path(a.fake_camera).resolve()), "--realtime", "--no-window"]
            frames = min(frames, 60)
        else:
            src = ["--source", str(a.camera)]
        arch = Path(a.live_ckpt).parent / "arch.json"              # E-V38 checkpoints carry their kind (width / depth / context)
        kind = a.live_kind or (json.loads(arch.read_text(encoding="utf-8")).get("kind", "FD") if arch.is_file() else "FD")
        cmd = [sys.executable, "-m", "motion_core.live"] + src + [
            "--posture", c["posture"], "--model", str(LIVE_MODEL), "--hpm-ckpt", str(a.live_ckpt), "--hpm-kind", kind, "--hpm-select", "track",
            "--hpm-device", a.live_device, "--record", "--max-frames", str(frames), "--out", str(out),
            "--source-type", "own_recording", "--rights", "self-filmed", "--consent", "yes", "--allowed-use", "research"]
        env = dict(os.environ)
        env["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"      # known cure for a very slow camera start with the MSMF backend
        env["PYTHONUTF8"] = "1"
        started = datetime.now().isoformat(timespec="seconds")
        try:
            rc = subprocess.run(cmd, cwd=str(ROOT), env=env).returncode
        except Exception as e:
            rc = -1
            say(f"  실행 실패: {e}")
        new = sorted(p for p in (out.iterdir() if out.is_dir() else []) if p.is_dir() and p.name not in before)
        info, sess = None, None
        for p in reversed(new):
            if (p / "session.json").is_file():
                sess, info = p, json.loads((p / "session.json").read_text(encoding="utf-8"))
                break
        ok = rc == 0 and info is not None
        k = next_take(folder, c["id"])
        d = dict(clip=c["id"], take=k, kind="live", session=a.session, role=meta["role"], posture=c["posture"], title=c["title_ko"],
                 status="complete" if ok else "failed", file="", live_session=str(sess) if sess else "", returncode=rc,
                 hpm_ckpt=str(a.live_ckpt), hpm_kind=kind,
                 command=" ".join(cmd[2:]), bands=dict(worn="not recorded"), started_at=started, tool=TOOL,
                 frames=info.get("frames") if info else None, fps_recorded=info.get("effective_fps") if info else None,
                 duration_s=None, longest_gap_ms=None,
                 summary=None if not info else dict(effective_fps=info.get("effective_fps"), median_ms=info.get("median_ms"),
                                                    p95_total_ms=info.get("p95_total_ms"), dropped=info.get("dropped_frames(gap>1.5x median)"),
                                                    hpm_median_ms=(info.get("hpm") or {}).get("median_ms"), estimator=info.get("estimator")))
        (folder / f"{c['id']}_t{k}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        if ok:
            s = d["summary"]
            say(f"  실시간 실행 저장: {sess}")
            say(f"  결과: {s['effective_fps']} fps · 처리 시간 중앙값: 카메라+MediaPipe+후처리 {s['median_ms'].get('total')} ms (P95 {s['p95_total_ms']} ms), "
                f"우리 모델은 따로 {s['hpm_median_ms'] and round(s['hpm_median_ms'], 1)} ms · 간격이 벌어진 프레임 {s['dropped']}개")
        else:
            say(f"  실시간 실행이 정상으로 끝나지 않았습니다 (코드 {rc}). 위에 나온 오류 내용을 그대로 보내 주세요. 나머지 촬영은 계속할 수 있습니다.")
        cap, cam = open_camera(cv2, a, clock, say)
        meta["camera"] = cam
        grab = Grabber(cv2, cap, clock, a.rotate)
        grab.start()
        t0 = time.perf_counter()
        while grab.get()[0] is None and time.perf_counter() - t0 < 10 and not grab.dead:
            time.sleep(0.01)
        if grab.get()[0] is None:
            raise SystemExit("실시간 실행 뒤 카메라를 다시 열지 못했습니다. 같은 명령을 다시 실행하면 이어집니다.")
        geometry()
        open_window()
        takes = write_index(folder, plan, meta)
        return ok

    WHITE, YELLOW, GREY, GREEN = (255, 255, 255), (255, 226, 90), (210, 210, 210), (140, 255, 160)
    RED = (255, 120, 110)
    help_wait = ("스페이스: 시작 · Tab: 건너뛰기 · Backspace: 이전(다시 찍기) · Esc: 끝내기",
                 "SPACE start   TAB skip   BACKSPACE previous (record again)   ESC quit")
    help_rec = ("녹화 중 — 스페이스: 멈춤(이 클립 다시)", "recording - SPACE: stop (record this clip again)")
    help_cnt = ("스페이스: 취소", "SPACE: cancel")

    def compose(frame, now):
        nonlocal state_key_prev, shot_i
        disp = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
        if not a.no_mirror:
            disp = cv2.flip(disp, 1)
        s = painter.s
        total = len(plan)
        c = plan[cursor] if cursor < total else None
        if mode == "wait":
            if c is None:
                key = ("done", cursor)
                band = painter.panel(key, [("이 묶음의 촬영 목록이 끝났습니다", "this session's list is finished", 54, GREEN),
                                           ("Esc로 닫기 · Backspace: 이전 클립으로", "ESC to close, BACKSPACE: previous clip", 30, WHITE),
                                           ("", "", 24, GREY)], help_wait)
            else:
                n_done = done_count(c)
                key = ("wait", cursor, n_done, band_note[0] if band_note else "")
                tag = (" [선택]" if c["optional"] else "") + (f" · 이미 {n_done}번 찍음" if n_done else "")
                tag_en = (" [optional]" if c["optional"] else "") + (f", {n_done} take(s) done" if n_done else "")
                band = painter.panel(key, [(f"[{cursor + 1}/{total}] {c['title_ko']}{tag}", f"[{cursor + 1}/{total}] {c['title_en']}{tag_en}", 54, YELLOW),
                                           (f"준비: {c['ready_ko']}", f"ready: {c['ready_en']}", 32, WHITE),
                                           ((band_note[0] + " · " if band_note else "") +
                                            (f"길이 {fmt_dur(c['total'])} · 스페이스를 누르면 {int(a.countdown)}초 뒤 시작" if c["kind"] != "live"
                                             else f"길이 {fmt_dur(c['total'])} · 스페이스를 누르면 실시간 창이 뜹니다"),
                                            (band_note[1] + "; " if band_note else "") + f"{int(c['total'])} s, starts {int(a.countdown)} s after SPACE",
                                            24, band_note[2] if band_note else GREY)], help_wait)
                if c.get("framing") == "full body":
                    m = int(0.04 * dh)
                    cv2.rectangle(disp, (m, m), (dw - m, dh - m), (90, 220, 90), 1, cv2.LINE_AA)
        elif mode == "count":
            first = c["steps"][0]
            key = ("count", cursor, auto_count)
            head = ("다음 클립이 곧 시작됩니다" if auto_count else "곧 시작합니다 — 자리로 가세요", "next clip starts soon" if auto_count else "starting soon - go to your place")
            band = painter.panel(key, [(f"[{cursor + 1}/{total}] {c['title_ko']}", f"[{cursor + 1}/{total}] {c['title_en']}", 62, YELLOW),
                                       (f"{head[0]} · {c['ready_ko']}", f"{head[1]}; {c['ready_en']}", 30, WHITE),
                                       (f"첫 동작: {first['ko']}", f"first: {first['en']}", 26, GREY)], help_cnt)
        else:
            el = now - rec["t0"]
            sch = rec["sched"]
            i = next((k for k, st in enumerate(sch) if el < st["end"]), len(sch) - 1)
            nxt = sch[i + 1] if i + 1 < len(sch) else None
            key = ("rec", cursor, i)
            band = painter.panel(key, [(sch[i]["ko"], f"NOW: {sch[i]['en']}", 72, WHITE),
                                       (f"다음: {nxt['ko']}" if nxt else "다음: 끝", f"next: {nxt['en']}" if nxt else "next: end", 46, YELLOW),
                                       (f"[{cursor + 1}/{total}] {c['title_ko']}", f"[{cursor + 1}/{total}] {c['title_en']}", 20, GREY)], help_rec)
            if "framing" in sch[i]["tags"]:
                m = int(0.04 * dh)
                cv2.rectangle(disp, (m, m), (dw - m, dh - m), (90, 220, 90), 1, cv2.LINE_AA)
        # ---- numbers and bars (drawn every frame with OpenCV: digits only)
        if mode == "count":
            left = max(0.0, (a.rest if auto_count else a.countdown) - (now - t_mode))
            txt = str(int(np.ceil(left)))
            scale_ = 9 * s
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale_, int(18 * s))
            org = ((dw - tw) // 2, (dh + th) // 2 + int(40 * s))
            cv2.putText(disp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale_, (0, 0, 0), int(34 * s), cv2.LINE_AA)
            cv2.putText(disp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale_, (90, 226, 255), int(18 * s), cv2.LINE_AA)
        elif mode == "rec":
            el = now - rec["t0"]
            sch = rec["sched"]
            i = next((k for k, st in enumerate(sch) if el < st["end"]), len(sch) - 1)
            st = sch[i]
            y0 = 0
            frac = min(1.0, max(0.0, (el - st["start"]) / max(st["end"] - st["start"], 1e-6)))
            cv2.rectangle(disp, (0, y0), (dw, y0 + int(12 * s)), (40, 40, 40), -1)
            cv2.rectangle(disp, (0, y0), (int(dw * frac), y0 + int(12 * s)), (90, 226, 255), -1)
            tot = c["total"]
            cv2.rectangle(disp, (0, y0 + int(12 * s)), (int(dw * min(1.0, el / tot)), y0 + int(17 * s)), (80, 80, 255), -1)
            txt = f"REC {int(el) // 60}:{int(el) % 60:02d} / {int(tot) // 60}:{int(tot) % 60:02d}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, 2)
            x = dw - tw - int(18 * s)
            cv2.putText(disp, txt, (x, y0 + int(52 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(disp, txt, (x, y0 + int(52 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(disp, (x - int(20 * s), y0 + int(44 * s)), int(9 * s), (60, 60, 255), -1, cv2.LINE_AA)
            cv2.rectangle(disp, (1, 1), (dw - 2, dh - 2), (60, 60, 255), max(2, int(4 * s)))
            if "beat_times" in rec and st["label"] in ("count_in", "phrase"):
                b = max(0, min(23, int((el - rec["beat_times"][0]) / (60.0 / c["bpm"]))))
                txt = str(b % 8 + 1)
                col = (90, 226, 255) if st["label"] == "phrase" else (200, 200, 200)
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 6 * s, int(12 * s))
                org = (dw - tw - int(40 * s), dh - int(80 * s))
                cv2.putText(disp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 6 * s, (0, 0, 0), int(24 * s), cv2.LINE_AA)
                cv2.putText(disp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 6 * s, col, int(12 * s), cv2.LINE_AA)
        canvas = np.vstack([band[0], disp, band[1]])
        if shots is not None and key != state_key_prev and shot_i < 80:
            cv2.imwrite(str(shots / f"{shot_i:03d}_{'_'.join(str(k) for k in key)}.jpg"), canvas)
            shot_i += 1
        state_key_prev = key
        return canvas

    try:
        while not quit_flag:
            if grab.dead:
                say("카메라 연결이 끊겼습니다.")
                break
            latest, n_frames = grab.get()
            now = clock.now()
            fresh = n_frames != last_n
            last_n = n_frames
            # ---- keys
            key = -1
            if not a.no_window:
                if fresh:
                    cv2.imshow(win, compose(latest[0], now))
                key = cv2.waitKey(1) & 0xFF
                if key == 255:
                    key = -1
                shown += fresh
                try:                                              # window closed with the X button = quit (checked a few times in a row)
                    gone = gone + 1 if shown > 20 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1 else 0
                except Exception:
                    gone = 0
                if gone >= 5:
                    key = 27
            else:
                if fresh and shots is not None:
                    compose(latest[0], now)
                clock.sleep(0.004 * a.time_scale)
            if key == -1 and (script or a.auto) and now - last_key_t > 0.4:
                tok = script[0] if script else ("space" if cursor < len(plan) else "q")
                if tok.startswith("abort:"):
                    abort_at[0] = float(tok.split(":")[1])
                    script.pop(0)
                    tok = None
                elif tok == "pause":
                    if mode == "count" and auto_count:
                        key = 32
                        script.pop(0)
                    tok = None
                elif mode == "wait":
                    key = {"space": 32, "n": 9, "b": 8, "q": 27}.get(tok, -1)
                    if script:
                        script.pop(0)
                if key != -1:
                    last_key_t = now
            if mode == "rec" and abort_at[0] is not None and now - rec["t0"] >= abort_at[0]:
                key, abort_at[0] = 32, None
            K_SPACE, K_QUIT, K_NEXT, K_BACK = key == 32, key in (27, ord("q"), ord("Q")), key in (9, ord("n"), ord("N")), key in (8, ord("b"), ord("B"))
            c = plan[cursor] if cursor < len(plan) else None
            # ---- state machine
            if mode == "wait":
                if K_QUIT:
                    quit_flag = True
                elif K_NEXT and cursor < len(plan):
                    cursor += 1
                elif K_BACK and cursor > 0:
                    cursor -= 1
                elif K_SPACE and c is not None:
                    if c["kind"] == "live":
                        if run_live(c) or a.auto:                 # the self-test (--auto) never repeats a failed run
                            cursor += 1
                        last_n, last_key_t, shown, gone = -1, clock.now(), 0, 0
                    else:
                        mode, t_mode, auto_count, last_sec = "count", now, False, None
                        voice.say(f"{int(a.countdown)}초 뒤에 시작합니다. 처음, " + c["steps"][0]["ko"])
            elif mode == "count":
                left = (a.rest if auto_count else a.countdown) - (now - t_mode)
                sec = int(np.ceil(left))
                if sec != last_sec and 0 < sec <= 3:
                    beeper.beep(880, 90)
                last_sec = sec
                if K_SPACE or K_QUIT or K_NEXT or K_BACK:
                    mode, t_mode = "wait", now
                    quit_flag = K_QUIT
                elif left <= 0:
                    start_clip(c)
                    mode, t_mode = "rec", now
            elif mode == "rec":
                el = now - rec["t0"]
                sch = rec["sched"]
                i = next((k for k, st in enumerate(sch) if el < st["end"]), len(sch) - 1)
                if i != last_step:
                    if last_step != -1:
                        beeper.beep(990, 70)
                    last_step = i
                for k in range(1, len(sch)):                      # --voice: name each coming action shortly before it starts
                    if k not in rec["spoken"] and el >= max(sch[k]["start"] - 2.6, 0.2) and el < sch[k]["end"]:
                        rec["spoken"].add(k)
                        if sch[k]["label"] not in ("still", "transition", "neutral", "neutral_end", "count_in"):
                            voice.say("다음, " + sch[k]["ko"])
                if "beat_times" in rec:
                    b = int((el - rec["beat_times"][0]) / (60.0 / c["bpm"])) if el >= rec["beat_times"][0] else -1
                    if b != last_beat and 0 <= b < 24:
                        beeper.beep(1500 if b % 8 == 0 else 1100, 45)
                        rec["beats"].append(round(el, 4))
                        last_beat = b
                if K_SPACE or K_QUIT:
                    finish_clip("aborted")
                    mode, t_mode = "wait", now
                    quit_flag = K_QUIT
                elif el >= c["total"]:
                    ok = finish_clip("complete")
                    chain = ok and c["chain"] and cursor + 1 < len(plan)
                    if ok:
                        cursor += 1
                    if chain:
                        mode, t_mode, auto_count, last_sec = "count", now, True, None
                        nx = plan[cursor]
                        voice.say("다음, " + next((st["ko"] for st in nx["steps"] if st["label"] not in ("still", "count_in")), nx["title_ko"]))
                    else:
                        mode, t_mode = "wait", now
            if not fresh and a.no_window is False:
                time.sleep(0.002)
    finally:
        if rec is not None:
            try:
                finish_clip("aborted")
            except Exception:
                pass
        grab.stop()
        cap.release()
        voice.close()
        if not a.no_window:
            cv2.destroyAllWindows()
        takes = write_index(folder, plan, meta)
        req = [c for c in plan if not c["optional"] and c["kind"] != "check"]
        left = [c for c in req if done_count(c) == 0]
        say(f"=== 끝. 필수 {len(req) - len(left)}/{len(req)}개 완료" + (f" · 남은 것: {', '.join(c['id'] for c in left[:8])}{' …' if len(left) > 8 else ''}" if left else " · 모두 완료")
            + f"  (선택 {sum(1 for c in plan if c['optional'] and done_count(c))}/{sum(1 for c in plan if c['optional'])})")
        say(f"    폴더: {folder}   다시 실행하면 남은 것부터 이어집니다.")
        logf.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
