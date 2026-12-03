"""Read-only checks for the GPU training interpreter and frozen V3 cache."""
import importlib.metadata
import json
import sys

import cv2
import numpy as np
import PIL
import torch

from experiment import original
from prepare import CACHE, JOINTS, cache_clip
from render_actions import VIDEOS


def check_runtime():
    print("Python", sys.executable, sys.version.split()[0], flush=True)
    print("NumPy", np.__version__, "OpenCV", cv2.__version__, "Pillow", PIL.__version__, flush=True)
    for package in ("mediapipe", "onnxruntime", "onnxruntime-gpu"):
        try:
            print(package, importlib.metadata.version(package), flush=True)
        except importlib.metadata.PackageNotFoundError:
            print(package, "not installed in this environment", flush=True)
    print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda, flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected Python environment")
    props = torch.cuda.get_device_properties(0)
    matrix = torch.randn(256, 256, device="cuda:0", requires_grad=True)
    (matrix @ matrix).square().mean().backward()
    torch.cuda.synchronize()
    if not torch.isfinite(matrix.grad).all().item():
        raise RuntimeError("Non-finite CUDA matrix gradient")
    print("GPU Training Test: SUCCESS", props.name, f"{props.total_memory / 2**30:.1f} GiB", matrix.grad.device,
          flush=True)


def check_recordings():
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf8"))
    expected_counts = {"ballet_0911": 160, "ballet_1607": 158, "chelsie_0256_take2": 356}
    if len(manifest) != len(expected_counts) or {item["clip"] for item in manifest} != set(expected_counts):
        raise ValueError("Unexpected recording identities in the frozen V3 manifest")
    print("V4 joint order", ", ".join(JOINTS), flush=True)
    for item in manifest:
        name = item["clip"]
        archive = CACHE / (name + ".npz")
        with np.load(archive, allow_pickle=False) as arrays:
            print(name, {key: str(arrays[key].shape) for key in arrays}, flush=True)
        rgb, affine, rt, mp, frames, times = cache_clip(archive)
        size = expected_counts[name]
        if len(rgb) != size or frames.shape != (size,) or times.shape != (size,):
            raise ValueError(f"Unexpected sample count or sequence shape for {name}")
        if not np.isfinite(times).all() or (np.diff(frames) <= 0).any() or (np.diff(times) <= 0).any():
            raise ValueError(f"Non-monotonic frame IDs or presentation timestamps: {name}")
        for teacher_name, (points, scores, source_points) in (("RTMPose", rt), ("MediaPipe", mp)):
            valid = np.isfinite(source_points).all(-1)
            if valid.sum() < 3 or not np.isfinite(points[valid]).all():
                raise ValueError(f"Missing valid coordinates for {name} {teacher_name}")
            projected = np.einsum("nij,nkj->nki", affine[:, :2, :2], points) + affine[:, None, :2, 2]
            error = np.linalg.norm(projected[valid] - source_points[valid], axis=-1)
            inside = ((points[valid] >= 0) & (points[valid] <= 127)).all(-1)
            if error.max() > .01 or inside.mean() < .5:
                raise ValueError(f"Coordinate units or affine disagree for {name} {teacher_name}")
            example = tuple(map(int, np.argwhere(valid)[0]))
            print(teacher_name, "round trip max px", float(error.max()), "in crop", float(inside.mean()),
                  "example source and crop", source_points[example].tolist(), points[example].tolist(), flush=True)
        capture = cv2.VideoCapture(str(VIDEOS / (name + ".webm")))
        try:
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Could not decode recording {name}")
            intervals = np.diff(times)
            print("Recording", name, "decoded size", frame.shape[:2][::-1],
                  "container FPS hint (unused)", capture.get(cv2.CAP_PROP_FPS),
                  "PTS sample interval s min/median/max",
                  [float(intervals.min()), float(np.median(intervals)), float(intervals.max())],
                  "sample span s", float(times[-1] - times[0]), flush=True)
        finally:
            capture.release()
    print("Verified V3 cache input frames", sum(expected_counts.values()), flush=True)


if __name__ == "__main__":
    check_runtime()
    check_recordings()
    original_groups, split = original(with_split_metadata=True)
    print("Original split", json.dumps(split, ensure_ascii=False), flush=True)
    print("Original training/development frame counts", {key: len(value) for key, value in original_groups.items()},
          flush=True)
