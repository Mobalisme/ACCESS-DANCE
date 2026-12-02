"""1. Paste YouTube URLs or a video path. By default, run all three assignment stages."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import gettempdir
from urllib.parse import urlsplit
from uuid import uuid4

# VS Code may start the Conda interpreter without activating its DLL search path.
conda_bin = Path(sys.prefix) / "Library" / "bin"
if os.name == "nt" and conda_bin.is_dir() and str(conda_bin) not in os.get_exec_path():
    os.environ["PATH"] = str(conda_bin) + os.pathsep + os.environ.get("PATH", "")

import cv2
import numpy as np

COURSE = Path.home() / "AI_ML_UnityProject" / "AI_ML_Python_Final" / "final_project"


@contextmanager
def scratch_directory(prefix):
    parent = Path(gettempdir()).resolve()
    directory = parent / (prefix + uuid4().hex)
    directory.mkdir()
    try:
        yield directory
    finally:
        if directory.resolve().parent == parent:
            shutil.rmtree(directory)


@contextmanager
def stage_course_file(root, relative_path):
    """Isolate the original script's import-time directory creation."""
    source = root / relative_path
    if not source.is_file():
        raise ValueError(f"Course file missing: {source}")
    with scratch_directory("access_dance_course_") as temp:
        staged = temp / relative_path
        staged.parent.mkdir(parents=True)
        shutil.copyfile(source, staged)
        yield staged


def import_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def probe_video(video):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Could not read video/FPS: {video}")
        return float(fps), int(count) if np.isfinite(count) and count > 0 else None
    finally:
        capture.release()


@contextmanager
def opencv_video(path):
    if str(path).isascii():
        yield path
        return
    # OpenCV's Windows video backend may reject paths with non-ASCII characters.
    try:
        probe_video(path)
    except ValueError:
        with scratch_directory("access_dance_video_") as temp:
            staged = temp / ("input" + path.suffix)
            shutil.copyfile(path, staged)
            yield staged
    else:
        yield path


def read_raw(path):
    with np.load(path, allow_pickle=False) as archive:
        rows = archive["data"]
    if rows.size == 0:
        raise ValueError("The original extractor did not detect a pose in this video.")
    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) % 33:
        raise ValueError("Expected complete 33-landmark frames in the course NPZ format.")
    ordered = rows[np.lexsort((rows[:, 1], rows[:, 0]))].reshape(-1, 33, 6)
    frames = ordered[:, 0, 0].astype(np.int64)
    if (np.any(ordered[:, :, 0] != frames[:, None]) or np.any(np.diff(frames) <= 0)
            or np.any(ordered[:, :, 1] != np.arange(33))):
        raise ValueError("Invalid or repeated frame/landmark IDs in the course NPZ file.")
    return frames, ordered[:, :, 2:5].copy(), ordered[:, :, 5].copy()


class ImageLandmarkRecorder:
    """Record the 2D output of the same pose calls used by the course extractor."""

    def __init__(self, model):
        self.model = model
        self.frames = []
        self.landmarks = []
        self.frame = 0

    def process(self, image):
        result = self.model.process(image)
        if result.pose_world_landmarks and result.pose_landmarks:
            self.frames.append(self.frame)
            self.landmarks.append([(p.x, p.y, p.visibility) for p in result.pose_landmarks.landmark])
        self.frame += 1
        return result

    def close(self):
        self.model.close()


def run_one(source, args):
    out = args.out / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    out.mkdir(parents=True)
    print(f"Results: {out}", flush=True)
    stage = "source"
    try:
        is_url = source.lower().startswith(("http://", "https://"))
        if is_url and urlsplit(source).hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
            raise ValueError("Enter a YouTube video URL or a local video path.")
        with stage_course_file(args.course, "scripts/p1_create_raw_keypoints.py") as script:
            module = import_script("course_extractor", script)
            if args.image_landmarks:
                module.pose_model = ImageLandmarkRecorder(module.pose_model)
            try:
                if is_url:
                    stage = "download"
                    video_dir = out / "video"
                    video_dir.mkdir()
                    module.RAW_VIDEO_DIR = str(video_dir)
                    path, _ = module.download_youtube(source)
                    video = Path(path).resolve()
                else:
                    video = Path(source).expanduser().resolve()
                    if not video.is_file():
                        raise ValueError(f"Video not found: {video}")
                stage = "extract"
                with opencv_video(video) as readable:
                    fps, count = probe_video(readable)
                    with scratch_directory("access_raw_") as tmp:
                        module.extract_3d_keypoints(str(readable), str(tmp), "raw_keypoints")
                        raw = tmp / "raw_keypoints.npz"
                        frames, _, _ = read_raw(raw)
                        shutil.copyfile(raw, out / raw.name)
                if args.image_landmarks:
                    recorder = module.pose_model
                    np.savez_compressed(out / "image_landmarks.npz",
                                        frame=np.asarray(recorder.frames, dtype=np.int64),
                                        landmarks=np.asarray(recorder.landmarks, dtype=np.float32))
            finally:
                module.pose_model.close()
        meta = {"source":source, "video":str(video), "fps":fps, "container_frames":count,
                "detected_frames":len(frames), "landmarks":33, "course":str(args.course.resolve())}
        (out / "source.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),encoding="utf-8")
        print(f"{len(frames)} frames verified, 33 landmarks per frame, XYZ + visibility.", flush=True)
        if not args.extract_only:
            stage = "post-processing"
            from access_dance_02_postprocess import main as postprocess
            postprocess([str(out)])
            stage = "comparison"
            from access_dance_03_compare import main as compare
            compare([str(out)])
    except Exception as error:
        message = f"{stage}: {type(error).__name__}: {error}"
        (out / "error.txt").write_text(message, encoding="utf-8")
        print(message, file=sys.stderr)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*")
    parser.add_argument("--course", type=Path, default=COURSE)
    parser.add_argument("--out", type=Path, help="Parent directory for results")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--image-landmarks", action="store_true", help="Also save matching image XY and visibility")
    args = parser.parse_args()
    args.out = args.out or args.course / "data/output/ACCESS_DANCE"
    sources = args.sources
    if not sources:
        value = input("YouTube URL(s), or one local video path: ").strip().strip('"')
        sources = value.split() if value.lower().startswith(("http://", "https://")) else [value]
    if not all(sources):
        parser.error("Please enter at least one source.")
    success = sum(run_one(source, args) for source in sources)
    print(f"Completed: {success}/{len(sources)}")
    return int(success != len(sources))


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
