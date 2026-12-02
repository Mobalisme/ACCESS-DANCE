"""Run the ACCESS DANCE comparisons with the instructor's MediaPipe project."""

import argparse
import ast
from contextlib import contextmanager
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import gettempdir
from uuid import uuid4

import cv2
import numpy as np
from scipy.signal import savgol_filter


COURSE = Path.home() / "AI_ML_UnityProject" / "AI_ML_Python_Final" / "final_project"
SHOULDERS = [11, 12]
WRISTS = [15, 16]
FEET = [31, 32]
BONES = {"left_upper_arm": (11, 13), "left_forearm": (13, 15),
         "right_upper_arm": (12, 14), "right_forearm": (14, 16)}
METHODS = {"A": "Raw", "B": "Foot height correction", "C": "B + smoothing",
           "D": "Shoulder-centered and scaled", "E": "D + smoothing"}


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


def extract(course, video, target):
    with stage_course_file(course, "scripts/p1_create_raw_keypoints.py") as staged:
        module = import_script("course_extractor", staged)
        try:
            module.extract_3d_keypoints(str(video), str(target.parent), target.stem)
        finally:
            module.pose_model.close()


def course_height_adjustment(course, raw):
    # Load the instructor's function exactly as written, independently of the Viser server.
    path = course / "scripts/p1_2_post_processing.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "create_height_corrected_target"]
    if len(functions) != 1:
        raise ValueError(f"Expected the instructor's height adjustment function in {path}")
    namespace = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace[functions[0].name](raw)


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


def smooth(points, frames, usable, window):
    result = points.copy()
    for joint in range(points.shape[1]):
        selected = np.flatnonzero(usable[:, joint] & np.isfinite(points[:, joint]).all(axis=1))
        for span in np.split(selected, np.flatnonzero(np.diff(frames[selected]) != 1) + 1):
            width = min(window, len(span) if len(span) % 2 else len(span) - 1)
            if width >= 3:
                result[span, joint] = savgol_filter(points[span, joint], width, 2, axis=0)
    return result


def conditions(course, frames, raw, visibility, threshold, window):
    usable = (visibility >= threshold) & np.isfinite(raw).all(axis=2)
    center = raw[:, SHOULDERS].mean(axis=1)
    valid = usable[:, SHOULDERS].all(axis=1)
    width = np.linalg.norm(raw[:, 11] - raw[:, 12], axis=1)
    valid &= np.isfinite(width) & (width > 1e-8)
    if not valid.any():
        raise ValueError("No frame has two reliable shoulder landmarks for normalization.")
    scale = float(np.median(width[valid]))
    height = course_height_adjustment(course, raw)
    centered = (raw - center[:, None, :]) / scale
    centered[~valid] = np.nan
    return {"A": raw, "B": height, "C": smooth(height, frames, usable, window),
            "D": centered, "E": smooth(centered, frames, usable & valid[:, None], window)}, usable, scale


def summarize(frames, versions, usable, scale):
    out = {}
    for key, motion in versions.items():
        entry = {}
        for name, (joint_a, joint_b) in BONES.items():
            lengths = np.linalg.norm(motion[:, joint_a] - motion[:, joint_b], axis=1)
            mask = usable[:, [joint_a, joint_b]].all(axis=1) & np.isfinite(lengths)
            values = lengths[mask]
            mean = values.mean() if values.size else 0
            entry[name] = {"frames": int(values.size), "length_cv_pct":
                           float(100 * values.std() / mean) if mean > 0 else None}
        for side, wrist in zip(("left", "right"), WRISTS):
            wrist_relative = motion[:, wrist] - motion[:, SHOULDERS].mean(axis=1)
            if key in "DE":
                wrist_relative *= scale
            valid = usable[:, [*SHOULDERS, wrist]].all(axis=1) & np.isfinite(wrist_relative).all(axis=1)
            pairs = valid[1:] & valid[:-1] & (np.diff(frames) == 1)
            triples = pairs[1:] & pairs[:-1]
            step = np.linalg.norm(np.diff(wrist_relative, axis=0), axis=1)[pairs]
            second = np.linalg.norm(np.diff(wrist_relative, n=2, axis=0), axis=1)[triples]
            entry[side + "_wrist"] = {"valid_frames": int(valid.sum()), "consecutive_pairs": int(pairs.sum()),
                                      "consecutive_triples": int(triples.sum()),
                                      "path_cm": float(100 * step.sum()) if step.size else None,
                                      "step_change_p95_cm": float(100 * np.percentile(second, 95)) if second.size else None}
        out[key] = entry
    return out


def plot_results(out, video, frames, versions, visibility, usable, scale, fps, pick):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mediapipe.python.solutions.pose import POSE_CONNECTIONS

    # Missing source frames break the plotted line without discarding the next valid sample.
    gap_before = np.flatnonzero(np.diff(frames) != 1) + 1
    axis_time = np.insert(frames / fps, gap_before, np.nan)
    raw = versions["A"]
    fig, axs = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    foot = np.min(raw[:, FEET, 1], axis=1)
    axs[0, 0].plot(axis_time, np.insert(foot, gap_before, np.nan) * 100, label="Lower toe (A)")
    axs[0, 0].set(title="Reference used for the height correction", ylabel="Model Y (cm)")
    for j, side in enumerate(("Left", "Right")):
        axs[0, 1].plot(axis_time, np.insert(visibility[:, FEET[j]], gap_before, np.nan), label=side)
    axs[0, 1].set(title="Toe landmark visibility", ylabel="Visibility", ylim=(0, 1.05))
    joint = max(WRISTS, key=lambda index: usable[:, index].sum())
    for key, motion in versions.items():
        mid = motion[:, SHOULDERS].mean(axis=1)
        if key in "ABC":
            y = np.where(usable[:, SHOULDERS].all(axis=1), mid[:, 1], np.nan)
            axs[1, 0].plot(axis_time, np.insert(y, gap_before, np.nan) * 100, label=key)
        rel = (motion[:, joint] - mid) * (scale if key in "DE" else 1.0)
        rel[~usable[:, [*SHOULDERS, joint]].all(axis=1)] = np.nan
        rel = np.insert(rel, gap_before, np.nan, axis=0)
        axs[1, 1].plot(axis_time, rel[:, 1] * 100, label=key)
        axs[2, 0].plot(rel[:, 0] * 100, rel[:, 1] * 100, label=key)
        lengths = np.linalg.norm(motion[:, 11] - motion[:, 13], axis=1) * (scale if key in "DE" else 1.0)
        lengths[~usable[:, [11, 13]].all(axis=1)] = np.nan
        axs[2, 1].plot(axis_time, np.insert(lengths, gap_before, np.nan) * 100, label=key)
    axs[1, 0].set(title="Estimated shoulder-center height", ylabel="Model Y (cm)")
    axs[1, 1].set(title=f"Wrist {joint} height relative to shoulders", ylabel="cm, original scale")
    axs[2, 0].set(title=f"Wrist {joint} trajectory (frontal projection)", xlabel="Relative X (cm)", ylabel="Relative Y (cm)")
    axs[2, 0].set_aspect("equal", adjustable="datalim")
    axs[2, 1].set(title="Estimated left upper-arm length", ylabel="cm, original scale")
    for index, ax in enumerate(axs.flat):
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        if index != 4:
            ax.set_xlabel("Source time (s, nominal FPS)")
    fig.savefig(out / "motion_comparison.png", dpi=170)
    plt.close(fig)

    frame_no = int(frames[pick])
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError(f"Could not decode requested source frame {frame_no}.")
    fig, axs = plt.subplots(1, 4, figsize=(13, 4), constrained_layout=True)
    fig.suptitle(f"Same source frame {frame_no} ({frame_no / fps:.2f} s)")
    axs[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    axs[0].set(title="Input video")
    axs[0].axis("off")
    render = [raw[pick], versions["B"][pick],
              versions["E"][pick] * scale + raw[pick, SHOULDERS].mean(axis=0)]
    lower = np.nanmin(render, axis=(0, 1)) - 0.06
    upper = np.nanmax(render, axis=(0, 1)) + 0.06
    for ax, points, label in zip(axs[1:], render, ("A  Raw", "B  Foot height", "E  Re-anchored for view")):
        for a, b in POSE_CONNECTIONS:
            valid = usable[pick, a] and usable[pick, b]
            ax.plot(points[[a, b], 0], points[[a, b], 1], color="#0074a8" if valid else "#aeb9bf",
                    linewidth=1.3, linestyle="-" if valid else ":")
        ax.scatter(points[:, 0], points[:, 1], c=np.where(usable[pick], "#0074a8", "#aeb9bf"), s=7)
        ax.set(title=label, xlabel="X (m)", xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
        ax.set_aspect("equal", adjustable="box")
        if not np.isfinite(points).any():
            ax.text(0.5, 0.5, "Shoulder visibility too low", ha="center", va="center", transform=ax.transAxes)
    axs[1].set_ylabel("Model Y (m)")
    fig.savefig(out / "same_frame.png", dpi=170)
    plt.close(fig)


def run(args):
    if not args.video.is_file():
        raise ValueError(f"Input video file missing: {args.video}")
    if not 0 <= args.visibility <= 1 or args.window < 5 or args.window % 2 != 1:
        raise ValueError("Use a visibility threshold in [0, 1] and an odd smoothing window >= 5.")
    if args.start_frame < 0 or (args.end_frame is not None and args.end_frame <= args.start_frame):
        raise ValueError("Use a nonnegative start and an exclusive end frame greater than the start.")
    args.out.mkdir(parents=True, exist_ok=False)
    raw_file = args.out / "raw_keypoints.npz"
    with opencv_video(args.video.resolve()) as video:
        fps, container_frames = probe_video(video)
        extract(args.course, video, raw_file)
        all_frames, raw, vis = read_raw(raw_file)
        end = args.end_frame if args.end_frame is not None else max(container_frames or 0, all_frames[-1] + 1)
        mask = (all_frames >= args.start_frame) & (all_frames < end)
        frames, raw, vis = all_frames[mask], raw[mask], vis[mask]
        if not len(frames):
            raise ValueError("No detected poses in the chosen source-frame interval.")
        variants, usable, scale = conditions(args.course, frames, raw, vis, args.visibility, args.window)
        toe_y = np.min(raw[:, FEET, 1], axis=1)
        toe_change = np.r_[0.0, np.where(np.diff(frames) == 1, np.abs(np.diff(toe_y)), 0.0)]
        if args.frame is None:
            valid = np.flatnonzero(np.isfinite(variants["E"]).all(axis=(1, 2)))
            pick = int(valid[np.argmax(toe_change[valid])])
        else:
            hits = np.flatnonzero(frames == args.frame)
            if not hits.size:
                raise ValueError("The chosen comparison frame has no detected pose in the interval.")
            pick = int(hits[0])
        np.savez_compressed(args.out / "comparison.npz", frame=frames, visibility=vis,
                            fps=fps, shoulder_scale_m=scale, comparison_frame=frames[pick], **variants)
        plot_results(args.out, video, frames, variants, vis, usable, scale, fps, pick)
    with (args.out / "frame_quality.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["source_frame", "nominal_seconds", "left_toe_visibility", "right_toe_visibility",
                         "toe_reference_m", "raw_shoulder_y_m", "height_corrected_shoulder_y_m", "clamped_joints"])
        for i, frame in enumerate(frames):
            writer.writerow([frame, frame / fps, *vis[i, FEET], toe_y[i], raw[i, SHOULDERS, 1].mean(),
                             variants["B"][i, SHOULDERS, 1].mean(), int((raw[i, :, 1] < toe_y[i]).sum())])
    clipping = raw[:, :, 1] < toe_y[:, None]
    upper_valid = usable[:, SHOULDERS].all(axis=1)
    y_shift = (variants["B"][:, SHOULDERS, 1] - raw[:, SHOULDERS, 1]).mean(axis=1)
    report = {"video_name": args.video.name, "source": args.source, "fps": fps,
              "container_reported_frames": container_frames, "detected_frames_total": int(len(all_frames)),
              "interval_start_inclusive": args.start_frame, "interval_end_exclusive": int(end),
              "detected_frames_in_interval": int(len(frames)), "comparison_frame": int(frames[pick]),
              "comparison_frame_manually_selected": args.frame is not None, "visibility_threshold": args.visibility,
              "frames_with_low_toe_visibility": int((~usable[:, FEET].all(axis=1)).sum()),
              "frames_with_clamped_upper_body_joints_0_to_24": int(clipping[:, :25].any(axis=1).sum()),
              "observed_shoulder_y_shift_range_cm": [float(100 * y_shift[upper_valid].min()),
                                                     float(100 * y_shift[upper_valid].max())],
              "shoulder_scale_m": scale, "savgol_max_window_frames": args.window,
              "methods": METHODS, "measurements": summarize(frames, variants, usable, scale)}
    (args.out / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Detected {len(frames)} frames in the analysis interval. Outputs: {args.out.resolve()}")


def view(args):
    try:
        import viser  # noqa: F401
    except ImportError as error:
        raise ValueError("Viser is missing. Install it in the course Python environment to open the viewer.") from error
    import time

    with np.load(args.comparison, allow_pickle=False) as data:
        frames, raw, fps = data["frame"], data["A"], float(data["fps"])
    course_viewer = import_script("course_viser", args.course / "utils/viser_test.py")
    viewer = course_viewer.PoseViser(fps=fps)
    slider = viewer.server.gui.add_slider("Detected pose index", min=0, max=max(1, len(frames) - 1),
                                          step=1, initial_value=0)
    label = viewer.server.gui.add_text("Source frame and nominal time", initial_value="", disabled=True)

    def show(_=None):
        index = min(int(slider.value), len(frames) - 1)
        viewer._update_frame(raw[index])
        label.value = f"{frames[index]}  /  {frames[index] / fps:.3f} s"

    slider.on_update(show)
    show()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        viewer.server.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, default=COURSE, help="Instructor's final_project directory")
    modes = parser.add_subparsers(dest="command", required=True)
    experiment = modes.add_parser("run")
    experiment.add_argument("video", type=Path)
    experiment.add_argument("--out", type=Path, required=True, help="New directory for this run")
    experiment.add_argument("--source", default="", help="Original video URL or attribution")
    experiment.add_argument("--start-frame", type=int, default=0)
    experiment.add_argument("--end-frame", type=int)
    experiment.add_argument("--frame", type=int, help="Source frame for the side-by-side figure")
    experiment.add_argument("--visibility", type=float, default=0.5)
    experiment.add_argument("--window", type=int, default=5)
    viewer = modes.add_parser("view")
    viewer.add_argument("comparison", type=Path)
    args = parser.parse_args()
    try:
        {"run": run, "view": view}[args.command](args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"ACCESS DANCE: {error}\n")


if __name__ == "__main__":
    main()
