"""Convert legacy unsupported video for local browser playback, keeping frame indices."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import gettempdir
from uuid import uuid4


def browser_video(source, v):
    if not source.is_file():
        raise FileNotFoundError(source)
    if v.get("playback_conversion") != "webm":
        return source
    dims = (v["width"], v["height"])
    stat = source.stat()
    mark = repr((source, stat.st_size, stat.st_mtime_ns, dims, v["fps"], v["total_frames"]))
    key = sha256(mark.encode()).hexdigest()[:24]
    cache = Path(gettempdir()) / "access_dance_playback"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / (key + ".webm")
    if destination.is_file():
        return destination
    try:
        import cv2
    except ImportError as error:
        raise ValueError("OpenCV가 필요합니다. ai_ml_final 환경에서 실행하세요.") from error
    print(f"Preparing browser playback for {v['video_id']} (one-time local WebM cache)", flush=True)
    temporary = cache / f"{key}-{uuid4().hex[:8]}.webm"
    capture = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"VP80"), v["fps"], dims)
    try:
        try:
            if not capture.isOpened() or not writer.isOpened():
                raise ValueError("원본 비디오 또는 WebM 인코더를 열 수 없습니다.")
            frames = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape[:2] != (dims[1], dims[0]):
                    raise ValueError("영상 해상도가 videos.csv와 다릅니다.")
                writer.write(frame)
                frames += 1
                if frames % 1000 == 0:
                    print(f"  {frames}/{v['total_frames']} frames", flush=True)
        finally:
            capture.release()
            writer.release()
        probe = cv2.VideoCapture(str(temporary))
        try:
            count = round(probe.get(cv2.CAP_PROP_FRAME_COUNT))
            if frames != v["total_frames"] or count != frames:
                raise ValueError("영상 프레임 수가 videos.csv 또는 변환본과 다릅니다.")
            if abs(probe.get(cv2.CAP_PROP_FPS) - v["fps"]) > .01:
                raise ValueError("변환본의 FPS가 등록 값과 다릅니다.")
        finally:
            probe.release()
        if not destination.is_file():
            os.replace(temporary, destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)
