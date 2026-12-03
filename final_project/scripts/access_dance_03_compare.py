"""3. Compare identical source frames, wrists, toe visibility and arm lengths."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from access_dance_01_extract import opencv_video, import_script, read_raw, recorded_course, recorded_video

SHOULDERS = [11, 12]
WRISTS = [15, 16]
FEET = [31, 32]
BONES = {"left_upper_arm": (11, 13), "left_forearm": (13, 15),
         "right_upper_arm": (12, 14), "right_forearm": (14, 16)}
METHODS = {"A": "Raw", "B": "Foot height correction", "C": "B + smoothing",
           "D": "Shoulder-centered and scaled", "E": "D + smoothing"}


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


def default_analysis():
    root = Path(__file__).resolve().parent.parent
    paths = [root / "analysis", *(root / "results").glob("*/*"),
             *(root / "data/output/ACCESS_DANCE").glob("*")]
    return [path for path in paths if (path / "comparison.npz").is_file()
            and (path / "raw_keypoints.npz").is_file()]


def terminal_summary(out, info, frames, versions, vis, usable, scale, threshold, window):
    raw_frames, raw, original_vis = read_raw(out / "raw_keypoints.npz")
    if not all(np.array_equal(a, b, equal_nan=True) for a, b in
               [(raw_frames, frames), (raw, versions["A"]), (original_vis, vis)]):
        raise ValueError("원본 NPZ와 비교 파일의 프레임, XYZ 또는 Visibility가 다릅니다.")
    print(f"분석 파일  {out.resolve()}")
    print(f"입력  {Path(info['video']).name}")
    print(f"검출  {len(frames):,} / {info['container_frames'] or '미상'}프레임  "
          f"· {raw.shape[1]}관절 XYZ · Visibility 원본 일치")
    for name, joints in [("손목", WRISTS), ("발끝", FEET)]:
        low = int((vis[:, joints] < threshold).any(axis=1).sum())
        print(f"한쪽 이상 {name} Visibility < {threshold:g}  {low:,}프레임 ({100*low/len(frames):.2f}%)")
    shifted = (versions["B"][:, SHOULDERS, 1] - raw[:, SHOULDERS, 1]).mean(axis=1) * 100
    clamped = raw[:, :, 1] < raw[:, FEET, 1].min(axis=1)[:, None]
    print(f"발끝 보정에 따른 어깨 Y 좌표 변화  {np.nanmin(shifted):.1f} ~ {np.nanmax(shifted):.1f} cm")
    print(f"음수 높이 제한  전체 {clamped.any(axis=1).sum()}프레임, "
          f"상체(0~24번) {clamped[:, :25].any(axis=1).sum()}프레임")
    print(f"어깨 너비 중앙값  {100*scale:.2f} cm  ·  중심 이동평균 최대 {window}프레임")
    metrics = summarize(frames, versions, usable, scale)
    print("\n조건                            오른손목 2차 차분 P95(cm)    왼쪽 전완 길이 CV(%)")
    labels = ["A 원본", "B 발끝 보정", "C B + 이동평균", "D 어깨 중심·너비", "E D + 이동평균"]
    for key, label in zip(METHODS, labels):
        vs = [metrics[key]["right_wrist"]["step_change_p95_cm"], metrics[key]["left_forearm"]["length_cv_pct"]]
        values = ["측정 불가" if val is None else f"{val:.2f}" for val in vs]
        print(f"{label:<23} {values[0]:>11}                 {values[1]:>10}")
    triples = metrics["A"]["right_wrist"]["consecutive_triples"]
    print(f"원본 오른손목 유효 연속 세 프레임 묶음 {triples:,}개. 2차 차분에는 빠른 안무도 포함됩니다.")

    parent = out.parent
    labels_csv = parent / "reviewed_segments.csv"
    frame_map = parent / "source_frame_map.csv"
    selection = parent / "report_metrics.json"
    if frame_map.is_file() and selection.is_file():
        # Use the report only to select the interval. Measure peaks from the NPZ.
        times = json.loads(selection.read_text(encoding="utf-8"))["plot_time"]
        with frame_map.open(encoding="utf-8-sig", newline="") as stream:
            seconds = {int(row["clip_frame"]): float(row["decoder_timestamp_ms"]) / 1000
                       for row in csv.DictReader(stream)}
        recording = np.array([seconds.get(int(frame), np.nan) for frame in frames])
        valid = (np.round(recording, 3) >= min(times)) & (np.round(recording, 3) <= max(times))
        valid &= usable[:, [*SHOULDERS, WRISTS[1]]].all(axis=1)
        print(f"\n보고서 그래프  녹화 {min(times):.2f} ~ {max(times):.2f}초")
        for key in ("A", "E"):
            y = versions[key][:, WRISTS[1], 1] - versions[key][:, SHOULDERS, 1].mean(axis=1)
            indices = np.flatnonzero(valid & np.isfinite(y))
            if indices.size:
                peak = indices[np.argmax(y[indices])]
                height_cm = y[peak] * (scale if key == "E" else 1) * 100
                print(f"{key} 어깨 대비 오른손목 최고점  {height_cm:.2f} cm (녹화 {recording[peak]:.3f}초)")
    if labels_csv.is_file() and frame_map.is_file():
        with labels_csv.open(encoding="utf-8-sig", newline="") as stream:
            segments = list(csv.DictReader(stream))
        counts = Counter(row["manual_label"] for row in segments)
        print("\n수동 구간  " + ", ".join(f"{key} {count}개" for key, count in counts.items()))
        long_enough = sum(int(row["clip_end_frame_exclusive"]) - int(row["clip_start_frame_inclusive"]) >= 30
                          for row in segments)
        print(f"원천 영상 {len({row['source_id'] for row in segments})}개, 30프레임 이상 구간 {long_enough}/{len(segments)}개.")


def arm_intervals(path, frames, usable, raw_cm):
    """Select the larger raw vertical range among wrists meeting the coverage rule."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    intervals = []
    for row in rows:
        if row["manual_label"] not in ("Arm Raise", "Arm Lower"):
            continue
        start, stop = int(row["clip_start_frame_inclusive"]), int(row["clip_end_frame_exclusive"])
        within = (frames >= start) & (frames < stop)
        candidates = []
        for wrist in WRISTS:
            indices = np.flatnonzero(within & usable[:, [*SHOULDERS, wrist]].all(axis=1))
            if len(indices) >= max(3, 0.8 * (stop - start)):
                extent = float(np.ptp(raw_cm[indices, wrist, 1]))
                candidates.append((extent, wrist, indices))
        if candidates:
            extent, wrist, indices = max(candidates, key=lambda x: x[0])
            intervals.append((row["clip_id"], wrist, indices, extent))
        else:
            intervals.append((row["clip_id"], None, np.array([], dtype=int), None))
    return intervals


def gap_experiment(frames, vis, centered_cm):
    """Hide observed high-visibility samples and score two reconstruction rules."""
    wrist = WRISTS[1]
    samples = []
    for start in range(0, len(frames) - 6, 7):
        span = slice(start, start + 7)
        if (np.any(np.diff(frames[span]) != 1) or
                not np.all(vis[span][:, [*SHOULDERS, wrist]] >= 0.8) or
                not np.isfinite(centered_cm[span, wrist]).all()):
            continue
        mid = start + 3
        for gap in (1, 3, 5):
            left = mid - gap // 2 - 1
            right = mid + gap // 2 + 1
            a, b = centered_cm[[left, right], wrist]
            observed = centered_cm[left + 1:right, wrist]
            fraction = (np.arange(1, gap + 1) / (gap + 1))[:, None]
            estimated = a + fraction * (b - a)
            def rmse(values):
                return float(np.sqrt(np.mean(np.sum((values - observed)**2, axis=1))))
            samples.append(dict(center_frame=int(frames[mid]), gap=gap,
                                hold_cm=rmse(a), linear_cm=rmse(estimated)))
    summary = []
    for gap in (1, 3, 5):
        rows = [r for r in samples if r["gap"] == gap]
        if rows:
            hold = np.array([r["hold_cm"] for r in rows])
            linear = np.array([r["linear_cm"] for r in rows])
            summary.append(dict(gap=gap, n=len(rows), hold_median_cm=float(np.median(hold)),
                                linear_median_cm=float(np.median(linear)), hold_p90_cm=float(np.percentile(hold, 90)),
                                linear_p90_cm=float(np.percentile(linear, 90)), linear_better=int((linear < hold).sum())))
    return summary, samples


def wrist_metrics(frames, points_cm, usable):
    valid = usable[:, [*SHOULDERS, WRISTS[1]]].all(axis=1)
    relative = points_cm[:, WRISTS[1]] - points_cm[:, SHOULDERS].mean(axis=1)
    valid &= np.isfinite(relative).all(axis=1)
    links = valid[1:] & valid[:-1] & (np.diff(frames) == 1)
    changes = np.linalg.norm(np.diff(relative, n=2, axis=0), axis=1)[links[1:] & links[:-1]]
    forearm = np.linalg.norm(points_cm[:, 13] - points_cm[:, 15], axis=1)
    lengths = forearm[usable[:, [13, 15]].all(axis=1) & np.isfinite(forearm)]
    return dict(triples=int(changes.size), right_p95_cm=float(np.percentile(changes, 95)) if changes.size else None,
                forearm_frames=int(lengths.size), left_cv_pct=float(100*lengths.std()/lengths.mean())
                if lengths.size and lengths.mean() > 0 else None)


def plot_experiments(out, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["conditions"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    blue, orange = "#12618c", "#b8562c"
    labels = [r["method"] for r in rows]
    ax = axes[0, 0]
    colors = {"D": "#88939d", "MA": blue, "SG": orange, "Co": "#397356"}
    ax.bar(labels, [r["right_p95_cm"] if r["right_p95_cm"] is not None else np.nan for r in rows],
           color=[colors.get(label[:2], "#88939d") for label in labels])
    ax.set(title="Frame-to-frame change in right wrist motion", ylabel="95th percentile of second difference (cm)")
    ax = axes[0, 1]
    for method, label, color in [("D", "Unfiltered", "#88939d"), ("MA5", "5-frame mean", blue),
                                 ("SG5", "5-frame quadratic", orange)]:
        clips = [r for r in result["arm_segments"] if r["method"] == method and r["wrist"] is not None]
        if clips:
            shifts = {"D": -0.24, "MA5": 0, "SG5": 0.24}
            x = np.arange(len(clips))
            ax.bar(x + shifts[method], [r["filtered_range_cm"] for r in clips], width=0.23, color=color, label=label)
            ax.set_xticks(x, [r["clip_id"].replace("_Arm_", "\n") for r in clips])
    ax.set(title="Within-gesture wrist height range", ylabel="Range above shoulder midpoint (cm)")
    if ax.has_data():
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
        ax.legend(fontsize=8, ncol=3, loc="upper center")
    ax = axes[1, 0]
    for method, color in [("D", "#88939d"), ("MA5", blue), ("SG5", orange)]:
        blocks = [r for r in result["blocks"] if r["method"] == method]
        ax.plot([r["block"] for r in blocks], [r["right_p95_cm"] for r in blocks], "o-", label=method, color=color)
    ax.set(title="Same recording, divided into six time blocks", xlabel="Time block", ylabel="Right wrist P95 (cm)")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    gaps = result["gap_summary"]
    for key, label, color in [("hold", "Hold last observation", "#88939d"), ("linear", "Linear interpolation", blue)]:
        xs = [r["gap"] for r in gaps]
        med = [r[key+"_median_cm"] for r in gaps]
        ax.plot(xs, med, "o-", color=color, label=label)
        ax.plot(xs, [r[key+"_p90_cm"] for r in gaps], "--", alpha=0.6, color=color)
    ax.set(title="Masked right wrist (solid: median, dashed: P90)", xlabel="Consecutive hidden frames",
           ylabel="3D reconstruction RMSE per gap (cm)", xticks=[1,3,5])
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(out / "experiment_comparison.png", dpi=170)
    plt.close(fig)


def run_experiments(out, frames, variants, vis, usable, scale, saved_window, threshold):
    from access_dance_02_postprocess import smooth

    raw_frames, raw, raw_vis = read_raw(out / "raw_keypoints.npz")
    if not all(np.array_equal(a, b, equal_nan=True) for a, b in
               [(raw_frames, frames), (raw, variants["A"]), (raw_vis, vis)]):
        raise ValueError("Comparison file does not match raw NPZ.")
    centered = variants["D"]
    valid = usable & np.isfinite(centered).all(axis=2)
    reference_cm = (raw - raw[:, SHOULDERS].mean(axis=1)[:, None]) * 100
    intervals = arm_intervals(out.parent / "reviewed_segments.csv", frames, valid, reference_cm)
    edges = np.linspace(frames[0], frames[-1] + 1, 7)
    conditions = [("D", None, 1), ("MA3", "mean", 3), ("MA5", "mean", 5),
                  ("MA7", "mean", 7), ("SG5", "quadratic", 5), ("SG7", "quadratic", 7),
                  ("Coherence5", "coherence", 5)]
    totals, blocks, episodes = [], [], []
    for name, method, width in conditions:
        points = smooth(centered, frames, valid, width, method) if method else centered
        if method == "mean" and width == saved_window and not np.allclose(points, variants["E"], equal_nan=True):
            raise ValueError("Moving average does not reproduce the saved course comparison E.")
        cm = points * (scale * 100)
        whole = wrist_metrics(frames, cm, valid)
        for i, (start, stop) in enumerate(zip(edges, edges[1:]), 1):
            take = (frames >= start) & (frames < stop)
            blocks.append(dict(method=name, block=i, start_frame=int(np.ceil(start)), stop_frame=int(np.ceil(stop)),
                               **wrist_metrics(frames[take], cm[take], valid[take])))
        differences = []
        for clip_id, wrist, indices, raw_extent in intervals:
            extent = None
            if wrist is not None:
                y = cm[indices, wrist, 1] - cm[indices][:, SHOULDERS, 1].mean(axis=1)
                extent = float(np.ptp(y))
                differences.append(abs(extent - raw_extent))
            episodes.append(dict(method=name, clip_id=clip_id, wrist=wrist, valid_frames=int(len(indices)),
                                 raw_range_cm=raw_extent, filtered_range_cm=extent))
        totals.append(dict(method=name, width=width, **whole, eligible_segments=len(differences),
                           reviewed_arm_segments=len(intervals),
                           range_difference_median_cm=float(np.median(differences)) if differences else None))
    gap_summary, gap_trials = gap_experiment(frames, vis, reference_cm)
    result = dict(visibility_threshold=threshold,
                  gap_visibility_threshold=0.8, segment_min_coverage=0.8, conditions=totals,
                  blocks=blocks, arm_segments=episodes, gap_summary=gap_summary, gap_trials=gap_trials)
    (out / "experiment_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                                  encoding="utf-8")
    plot_experiments(out, result)
    def fmt(value):
        return "—" if value is None else f"{value:.2f}"
    print("조건   오른손목 급변 P95(cm)    왼쪽 전완 길이 CV(%)    동작 폭의 원본 대비 절대 차이 중앙값(cm)")
    for row in totals:
        print(f"{row['method']:5} {fmt(row['right_p95_cm']):>16} {fmt(row['left_cv_pct']):>21} "
              f"{fmt(row['range_difference_median_cm']):>24}")
    print(f"동작 폭 평가  {totals[0]['eligible_segments']}/{len(intervals)}개 수동 팔 구간")
    print("원본 대비 MA5 오른손목 급변 P95 · 시간순 6구간 (cm)")
    for a, b in zip([x for x in blocks if x['method']=="D"], [x for x in blocks if x['method']=="MA5"]):
        print(f"  {a['block']}구간  {fmt(a['right_p95_cm'])} → {fmt(b['right_p95_cm'])}  ({a['triples']}묶음)")
    print("가상 결측 복원 · 이전값 유지 / 선형 보간 · 구간별 3D RMSE 중앙값(cm)")
    for row in gap_summary:
        print(f"  {row['gap']}프레임  {row['hold_median_cm']:.2f} / {row['linear_median_cm']:.2f}  "
              f"(같은 중심 {row['n']}개, 보간 오차가 작은 경우 {row['linear_better']}개)")
    print(out / "experiment_results.json")
    return result


def collect_image_statistics(video, path):
    from access_dance_02_postprocess import ImageCellGrid

    width, height, step = 208, 180, 30
    grids = {f"phase{phase}_{geometry}": ImageCellGrid(width, height, geometry, phase)
             for phase in (0, 3) for geometry in ("square", "hex")}
    stats, frames, previous = {}, [], None
    with opencv_video(video) as readable:
        cap = cv2.VideoCapture(str(readable))
        try:
            if not cap.isOpened():
                raise ValueError(f"Video could not be opened: {video}")
            expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            index = 0
            while cap.grab():
                if index % step == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError(f"Frame {index} could not be decoded.")
                    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    for prefix, grid in grids.items():
                        for model, gram in grid.frame_statistics(grey, previous).items():
                            stats.setdefault(prefix.split("_")[0] + "_" + model, []).append(gram)
                    frames.append(index)
                    previous = grey
                index += 1
        finally:
            cap.release()
    if expected > 0 and index != expected:
        raise ValueError(f"Decoded {index} of {expected} frames.")
    if len(frames) < 10:
        raise ValueError("At least ten sampled video frames are needed.")
    np.savez_compressed(path, frame=frames, length=index, **stats)


def plot_image_grid(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from access_dance_02_postprocess import ImageCellGrid

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, geometry, title in zip(axes.flat[:3], ("square", "hex", "hex"),
                                   ("Square: 8 neighbours", "Hexagon: 6 neighbours", "Hexagon: 7-cell pooling")):
        grid = ImageCellGrid(208, 180, geometry, phase=0)
        ids = grid.ids.reshape(180, 208)
        target = ids[90, 103]
        idx = np.flatnonzero(grid.active == target).item()
        colors = np.zeros(len(grid.cells), dtype=int)
        if title.endswith("pooling"):
            colors[grid.coarse[idx]] = 1
        colors[grid.near[idx]] = 2
        if geometry == "square":
            colors[grid.diagonals[idx]] = 2
        colors[target] = 3
        ax.imshow(colors[ids], cmap=ListedColormap(["#fcfcfa", "#f3cba4", "#73b8cd", "#293d50"]),
                  vmin=0, vmax=3, interpolation="nearest")
        yy, xx = np.where(ids[:, 1:] != ids[:, :-1])
        vertical = np.stack([np.column_stack([xx+.5, yy-.5]), np.column_stack([xx+.5, yy+.5])], axis=1)
        yy, xx = np.where(ids[1:] != ids[:-1])
        horizontal = np.stack([np.column_stack([xx-.5, yy+.5]), np.column_stack([xx+.5, yy+.5])], axis=1)
        ax.add_collection(LineCollection(np.concatenate([vertical, horizontal]), colors="#a3aeb4", linewidths=.4))
        ax.set(xlim=(73, 133), ylim=(120, 60), title=title)
        ax.axis("off")
    ax = axes[1, 1]
    models = ["square8", "square8_edge", "hex6", "hex6_pool7", "hex6_pool7_edge"]
    names = ["Square 8", "Square 8 + direction", "Hex 6", "Hex 6 + pooling", "Hex 6 + both"]
    lookup = {row["grid"]: row["rmse"] for row in rows}
    for phase, mark in [(0, "o"), (3, "x")]:
        ax.plot([lookup[f"phase{phase}_{name}"] for name in models], np.arange(len(models)), mark,
                label=f"Grid offset {phase} px")
    ax.set(yticks=np.arange(len(names)), yticklabels=names, xlabel="Pixel RMSE (grey levels, lower is better)",
           title="Same 56 evaluation frames")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.legend(fontsize=8)
    fig.suptitle("Reconstruct the hidden centre using neighbouring cells", fontsize=16)
    fig.savefig(out / "image_grid_comparison.png", dpi=150)
    plt.close(fig)


def image_grid_experiment(out, video=None):
    stats_path = out / "image_grid_statistics.npz"
    if video is not None:
        collect_image_statistics(video, stats_path)
    if not stats_path.exists():
        raise ValueError("Provide --video with the analysis MP4 to compute pixel statistics first.")
    rows = []
    with np.load(stats_path, allow_pickle=False) as archive:
        frames = archive["frame"]
        n = int(archive["length"])
        # Time blocks and a gap keep adjacent training/test frames apart.
        train, test = frames < .60*n, frames >= .67*n
        keys = [k for k in archive.files if k not in {"frame", "length"} and not k.endswith("_changed")]
        for key in sorted(keys):
            all_grams = archive[key]
            fit = all_grams[train].sum(axis=0)
            weights = np.linalg.lstsq(fit[:-1, :-1], fit[:-1, -1], rcond=1e-12)[0]
            residual = np.r_[weights, -1.]
            holdout = all_grams[test]
            sse = np.maximum(0., np.einsum("i,tij,j->t", residual, holdout, residual))
            counts = holdout[:, -2, -2]
            changed = archive[key + "_changed"][test]
            changed_count = int(changed[:, -2, -2].sum())
            changed_sse = np.maximum(0., np.einsum("i,tij,j->t", residual, changed, residual)).sum()
            rows.append(dict(grid=key, params=len(weights), weights=weights[:-1].tolist(), bias=float(weights[-1]),
                             rmse=float(255*np.sqrt(sse.sum()/counts.sum())),
                             changed_pixels=changed_count, all_pixels=int(counts.sum()),
                             changed_rmse=float(255*np.sqrt(changed_sse/changed_count)) if changed_count else None,
                             frame_rmse=(255*np.sqrt(sse/counts)).tolist()))
    results = dict(image_size_wh=[208,180], cell_area_px2=36, border_px=36, sample_stride_frames=30,
                   phase_offsets_xy=[[0,0],[3,3]], changed_threshold_grey=20, edge_scale_grey=12,
                   train_frames=frames[train].tolist(), test_frames=frames[test].tolist(),
                   omitted_frames=frames[~(train|test)].tolist(), conditions=rows)
    (out / "image_grid_results.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    plot_image_grid(out, rows)
    print(f"Image reconstruction: {train.sum()} training frames, {test.sum()} held-out, "
          f"{(~(train|test)).sum()} buffer frames. Unit: grey level 0-255.")
    for row in rows:
        moving = "n/a" if row['changed_rmse'] is None else f"{row['changed_rmse']:.3f}"
        print(f"{row['grid']:28} params={row['params']:2}  RMSE={row['rmse']:.3f}  changed={moving}")


def wrist_cells(xy, pitch, offset, geometry):
    """Equal-area infinite XY grids. Pitch is the side of the comparison square."""
    from access_dance_02_postprocess import hex_pixel_cells

    local = xy - offset
    if geometry == "square":
        ids = np.floor(local / pitch + 0.5).astype(np.int64)
        return ids, ids * pitch + offset
    ids = hex_pixel_cells(local[:, 0], local[:, 1], pitch)
    q, r = ids.T
    spacing = pitch * np.sqrt(2 / np.sqrt(3))
    centers = spacing * np.column_stack((q + r / 2, np.sqrt(3) * r / 2))
    return ids, centers + offset


def wrist_direction(delta, sectors):
    angle = np.degrees(np.arctan2(delta[:, 1], delta[:, 0])) % 360
    width = 360 / sectors
    assignment = np.floor(angle / width + 0.5).astype(int) % sectors
    error = np.abs((angle - width * assignment + 180) % 360 - 180)
    return assignment, error


def plot_wrist_map(out, frames, xy, valid, summary, maps, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LogNorm
    from matplotlib.cm import ScalarMappable

    fig, axes = plt.subplots(2, 3, figsize=(14, 8.0), constrained_layout=True)
    sides = ("Left", "Right")
    colors = ("#086a8a", "#ba4b2c")
    pitch = summary["map_pitch_shoulder_width"]
    radius = pitch * np.sqrt(2 / np.sqrt(3)) / np.sqrt(3)
    angle = np.radians(np.arange(30, 390, 60))
    corners = radius * np.column_stack([np.cos(angle), np.sin(angle)])
    max_count = max(int(x["counts"].max()) for x in maps if len(x["counts"]))
    norm = LogNorm(1, max(2, max_count))
    bound = np.ceil((np.abs(xy[valid]).max() + radius)*2)/2
    def plane(ax):
        ax.set(xlim=(-bound,bound), ylim=(-bound,bound), xlabel="X / shoulder width", ylabel="Y / shoulder width")
        ax.set_aspect("equal")
        ax.axhline(0, color="#aab8c2", lw=.6, zorder=0)
        ax.axvline(0, color="#aab8c2", lw=.6, zorder=0)
    for hand, ax in enumerate(axes[0, :2]):
        data = maps[hand]
        poly = PolyCollection(data["centers"][:, None, :] + corners, cmap="viridis", norm=norm,
                              edgecolors="white", linewidths=.17)
        poly.set_array(data["counts"])
        ax.add_collection(poly)
        plane(ax)
        ax.set_title(f"{sides[hand]} wrist occupancy  ·  {int(valid[:,hand].sum()):,} frames", loc="left")
    fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=axes[0,:2], shrink=.77, label="Frames per cell")
    ax = axes[0, 2]
    for hand, (side, color) in enumerate(zip(sides,colors)):
        n = np.asarray(summary["wrists"][side.lower()]["six_sector_counts"])
        if n.sum():
            ax.bar(np.arange(6)+(hand-.5)*.34, n*100/n.sum(), width=.33, label=side, color=color)
    ax.set(title="Direction of valid moving steps", ylabel="Share of steps within each wrist (%)",
           xlabel="Nearest XY heading from +X (degrees)", xticks=np.arange(6), xticklabels=np.arange(0,360,60))
    if ax.has_data():
        ax.legend(frameon=False)
    for index, ax in enumerate(axes[1, :2]):
        plane(ax)
        if index >= len(examples):
            ax.set_title("No matching annotated interval")
            continue
        row = examples[index]
        start, stop = int(row["clip_start_frame_inclusive"]), int(row["clip_end_frame_exclusive"])
        for hand, (side, color) in enumerate(zip(sides,colors)):
            keep = np.flatnonzero((frames >= start) & (frames < stop) & valid[:,hand])
            for run in np.split(keep, np.flatnonzero(np.diff(frames[keep]) != 1)+1):
                if len(run):
                    path = xy[run, hand]
                    ax.plot(*path.T, color=color, lw=1.5, alpha=.85)
                    ax.scatter(*path.T, s=7, color=color)
            if len(keep):
                ax.scatter(*xy[keep[0],hand], marker="o", s=45, facecolor="white", edgecolor=color, zorder=4)
                ax.scatter(*xy[keep[-1],hand], marker="x", s=42, color=color, zorder=4)
        ax.set_title(f"{row['clip_id'].replace('_',' ')}  ·  {float(row['recording_start_s']):.2f}–"
                     f"{float(row['recording_end_s_exclusive']):.2f} s", loc="left")
        ax.set_xlabel("X / shoulder width   (open circle: start, ×: end)")
    ax = axes[1, 2]
    for geometry, marker, color in [("square", "s", "#677985"), ("hex", "o", "#268567")]:
        for pitch in summary["tested_pitches_shoulder_width"]:
            vals = [r["mean_error_cm"] for r in summary["spatial_comparison"]
                    if r["geometry"]==geometry and r["pitch_shoulder_width"]==pitch]
            ax.scatter([pitch]*len(vals), vals, marker=marker, alpha=.55, s=36, color=color,
                       label=geometry if pitch==summary["tested_pitches_shoulder_width"][0] else None)
    ax.set(title="Position error from cell-centre encoding", xlabel="Square-equivalent pitch / shoulder width",
           ylabel="Mean XY residual (cm)", xticks=summary["tested_pitches_shoulder_width"])
    ax.legend(frameon=False)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("ACCESS DANCE   |   Measured wrist motion on an equal-area hexagonal grid", fontsize=15)
    fig.savefig(out / "motion_map.png", dpi=155)
    plt.close(fig)

    # Single panel for the four-slide report. The line and cell observations share the same XY axes.
    fig, ax = plt.subplots(figsize=(5.3, 4.9), constrained_layout=True)
    data = maps[1]
    poly = PolyCollection(data["centers"][:,None,:]+corners, cmap="viridis", norm=norm,
                          edgecolors="white", linewidths=.26)
    poly.set_array(data["counts"])
    ax.add_collection(poly)
    plane(ax)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_title("Right wrist   |   shoulder-centred XY", loc="left", fontsize=13)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), ax=ax, shrink=.72, pad=.02)
    bar.set_label("Frames per cell")
    for row in examples:
        if row["clip_id"] != "05_Arm_Raise":
            continue
        start, stop = int(row["clip_start_frame_inclusive"]), int(row["clip_end_frame_exclusive"])
        keep = np.flatnonzero((frames >= start) & (frames < stop) & valid[:,1])
        if len(keep):
            for run in np.split(keep, np.flatnonzero(np.diff(frames[keep])!=1)+1):
                path = xy[run,1]
                ax.plot(*path.T, color="white", lw=3.6, zorder=3)
                ax.plot(*path.T, color="#c33c1c", lw=1.7, zorder=4, marker=".", ms=3)
            ax.scatter(*xy[keep[0],1], marker="o", s=50, color="white", edgecolor="#b83315",
                       linewidth=1.8, zorder=5, label="Start")
            ax.scatter(*xy[keep[-1],1], marker="X", s=65, color="#b83315", edgecolor="white",
                       linewidth=1, zorder=5, label="End")
            ax.legend(title="05 Arm Raise\n"
                      f"{float(row['recording_start_s']):.2f}–{float(row['recording_end_s_exclusive']):.2f} s",
                      frameon=False, loc="upper right", fontsize=8, title_fontsize=9)
    fig.savefig(out / "motion_map_example.png", dpi=160)
    plt.close(fig)


def motion_map(out):
    with np.load(out / "comparison.npz", allow_pickle=False) as z:
        frames, raw, vis = z["frame"], z["A"], z["visibility"]
        scale, threshold, fps = float(z["shoulder_scale_m"]), float(z["visibility_threshold"]), float(z["fps"])
        usable = z["usable"]
    if not np.isfinite([scale, fps]).all() or min(scale, fps) <= 0 or not np.all(np.diff(frames) > 0):
        raise ValueError("Motion map needs a positive shoulder scale, FPS and increasing frame numbers.")
    xyz = (raw[:, WRISTS] - raw[:, SHOULDERS].mean(axis=1)[:,None]) / scale
    xy = xyz[:, :, :2]
    valid = (usable[:,WRISTS] & usable[:,SHOULDERS].all(axis=1)[:,None] &
             (vis[:,WRISTS] >= threshold) & np.isfinite(xyz).all(axis=2))
    if not valid.any():
        raise ValueError("No visible wrist observations with two usable shoulders.")
    pitch, speeds, pitches = .20, .60, [.10, .20, .30]
    summary = dict(axes="course world X, Y; shoulder midpoint origin; median shoulder width scale; depth omitted",
                   projection="fixed course axes without body-orientation alignment",
                   shoulder_width_m=scale, visibility_threshold=threshold, fps=fps, frames=len(frames),
                   min_projected_speed_shoulder_width_per_s=speeds, tested_pitches_shoulder_width=pitches,
                   map_pitch_shoulder_width=pitch, map_offset_xy=[0.,0.], square_area_in_widths_squared=pitch**2,
                   map_hex_edge_shoulder_width=pitch*np.sqrt(2/np.sqrt(3))/np.sqrt(3),
                   position_encoding="nearest centre on unbounded grids; square half ties toward +axis; hex cube rounding to even, repair largest residual in q,r,s order",
                   direction_encoding="each valid frame pair exactly one frame apart; heading from observed XY displacement, not cell transitions; positive-angle bins win bisector ties",
                   wrists={}, spatial_comparison=[], heading_comparison={})
    xy_all = xy[valid]
    for size in pitches:
        for offset in np.array([[0,0],[.5,0],[0,.5],[.5,.5]])*size:
            for geometry in ("square", "hex"):
                ids, centers = wrist_cells(xy_all, size, offset, geometry)
                errors = np.linalg.norm(xy_all-centers, axis=1)*scale*100
                summary["spatial_comparison"].append(dict(geometry=geometry, pitch_shoulder_width=size,
                    offset_xy=offset.tolist(), observations=len(ids), occupied_cells=len(np.unique(ids,axis=0)),
                    mean_error_cm=float(errors.mean()), rmse_cm=float(np.sqrt(np.mean(errors**2))),
                    p95_error_cm=float(np.percentile(errors,95))))
    maps, all_steps = [], []
    with (out/"motion_map_cells.csv").open("w", newline="", encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["wrist","q","r","center_x_width","center_y_width","frames",
                         *[f"departure_{a}deg" for a in range(0,360,60)]])
        for hand, side in enumerate(("left","right")):
            good = valid[:,hand]
            coords, centers = wrist_cells(xy[good,hand], pitch, np.zeros(2), "hex")
            cells, first, inverse, counts = np.unique(coords,axis=0,return_index=True,return_inverse=True,
                                                      return_counts=True)
            cell_ids=np.full(len(frames),-1,dtype=int)
            cell_ids[good]=inverse.ravel()
            delta3=np.diff(xyz[:,hand],axis=0)
            consecutive=(np.diff(frames)==1) & good[1:] & good[:-1]
            active=consecutive & (np.linalg.norm(delta3[:,:2],axis=1)*fps > speeds)
            depth_only=consecutive & ~active & (np.linalg.norm(delta3,axis=1)*fps > speeds)
            path_xy=float(np.linalg.norm(delta3[consecutive,:2],axis=1).sum())
            path_xyz=float(np.linalg.norm(delta3[consecutive],axis=1).sum())
            steps=delta3[active,:2]
            all_steps.append(steps)
            bins,_=wrist_direction(steps,6)
            departures=np.zeros((len(cells),6),dtype=int)
            np.add.at(departures,(cell_ids[:-1][active],bins),1)
            for cell, center, count, hist in zip(cells,centers[first],counts,departures):
                writer.writerow([side,*cell,*center,count,*hist])
            maps.append(dict(centers=centers[first],counts=counts))
            summary["wrists"][side]=dict(valid_frames=int(good.sum()), occupied_hex_cells=len(cells),
                consecutive_pairs=int(consecutive.sum()), moving_pairs=len(steps),
                below_deadzone=int(consecutive.sum()-len(steps)), projection_hides_3d_motion=int(depth_only.sum()),
                summed_xy_cm=path_xy*scale*100, summed_xyz_cm=path_xyz*scale*100,
                xy_over_xyz_path_fraction=path_xy/path_xyz if path_xyz>0 else None,
                six_sector_counts=departures.sum(axis=0).tolist())
    steps=np.concatenate(all_steps)
    for sectors in (4,6,8):
        _, error=wrist_direction(steps,sectors)
        summary["heading_comparison"][str(sectors)]=dict(steps=len(error),
            mean_absolute_error_deg=float(np.mean(error)) if error.size else None,
            p95_error_deg=float(np.percentile(error,95)) if error.size else None)
    annotations=out.parent/"reviewed_segments.csv"
    examples=[]
    if annotations.exists():
        with annotations.open(encoding="utf-8-sig",newline="") as stream:
            examples=[r for r in csv.DictReader(stream) if r["clip_id"] in ("05_Arm_Raise","06_Arm_Lower")]
    summary["illustrated_intervals"]=[dict(clip_id=r["clip_id"],
        source_video_id=r["source_id"], start_s=float(r["recording_start_s"]),
        stop_s_exclusive=float(r["recording_end_s_exclusive"]),
        start_clip_frame=int(r["clip_start_frame_inclusive"]), stop_clip_frame_exclusive=int(r["clip_end_frame_exclusive"]))
        for r in examples]
    lookup={}
    time_file=out.parent/"source_frame_map.csv"
    if time_file.exists():
        with time_file.open(encoding="utf-8-sig",newline="") as stream:
            lookup={int(r["clip_frame"]): (r["recording_frame"], float(r["decoder_timestamp_ms"])/1000)
                    for r in csv.DictReader(stream)}
    with (out/"motion_map_examples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["clip_id","clip_frame","recording_frame","recording_s","wrist","usable",
                         "x_width","y_width","z_width","q","r"])
        for row in summary["illustrated_intervals"]:
            take=np.flatnonzero((frames>=row["start_clip_frame"]) & (frames<row["stop_clip_frame_exclusive"]))
            for i in take:
                for h,side in enumerate(("left","right")):
                    point=[""]*5
                    if valid[i,h]:
                        ids,_=wrist_cells(xy[i:i+1,h],pitch,np.zeros(2),"hex")
                        point=[*xyz[i,h],*ids[0]]
                    writer.writerow([row["clip_id"],frames[i],*lookup.get(int(frames[i]),("","")),
                                     side,int(valid[i,h]),*point])
    (out/"motion_map_results.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    plot_wrist_map(out, frames, xy, valid, summary, maps, examples)
    for side,row in summary["wrists"].items():
        print(f"{side}: {row['valid_frames']} wrist frames, {row['occupied_hex_cells']} occupied cells, "
              f"{row['moving_pairs']}/{row['consecutive_pairs']} moving/consecutive pairs")
    for row in summary["spatial_comparison"]:
        if row["pitch_shoulder_width"]==pitch and row["offset_xy"]==[0,0]:
            print(f"{row['geometry']} equal-area XY quantization RMSE: {row['rmse_cm']:.3f} cm")
    for n,row in summary["heading_comparison"].items():
        err=row["mean_absolute_error_deg"]
        print(f"{n} directions: {row['steps']} steps, mean angular error "
              f"{'n/a' if err is None else f'{err:.2f} deg'}")
    print(out / "motion_map_results.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--frame", type=int, help="Original video frame index")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--viser", action="store_true", help="Open instructor's raw 3D viewer")
    mode.add_argument("--summary", action="store_true", help="Verify saved NPZ files and print measurements")
    mode.add_argument("--experiments", action="store_true", help="Recompute window, motion-range and missing-wrist experiments")
    mode.add_argument("--image-grid", action="store_true", help="Fit and evaluate the image reconstruction kernels")
    mode.add_argument("--motion-map", action="store_true", help="Map visible wrist tracks to occupancy and six XY directions")
    parser.add_argument("--video", type=Path, help="With --image-grid, recompute statistics from the input video")
    args = parser.parse_args(argv)
    out = args.run_dir
    if out is None:
        candidates = default_analysis() if args.summary or args.experiments or args.image_grid or args.motion_map else []
        if len(candidates) != 1:
            parser.error("Specify the analysis directory containing comparison.npz and raw_keypoints.npz.")
        out = candidates[0]
    if args.video and not args.image_grid:
        parser.error("--video is used with --image-grid.")
    if args.image_grid:
        image_grid_experiment(out, args.video)
        return
    if args.motion_map:
        motion_map(out)
        return
    info = json.loads((out / "source.json").read_text(encoding="utf-8"))
    args.comparison = out / "comparison.npz"
    args.course = recorded_course(info)
    if args.viser:
        view(args)
        return
    with np.load(args.comparison, allow_pickle=False) as archive:
        variants = {key: archive[key] for key in METHODS}
        frames, vis, usable = archive["frame"], archive["visibility"], archive["usable"]
        scale, fps = float(archive["shoulder_scale_m"]), float(archive["fps"])
        threshold, window = float(archive["visibility_threshold"]), int(archive["smoothing_window"])
    if args.summary:
        terminal_summary(out, info, frames, variants, vis, usable, scale, threshold, window)
        return
    if args.experiments:
        run_experiments(out, frames, variants, vis, usable, scale, window, threshold)
        return
    raw, height = variants["A"], variants["B"]
    valid = np.flatnonzero(np.isfinite(variants["E"][:, SHOULDERS]).all(axis=(1,2)))
    if args.frame is None:
        pick = int(valid[len(valid)//2])
    else:
        hit = np.flatnonzero(frames == args.frame)
        if not len(hit):
            parser.error("The selected source frame has no detected pose.")
        pick = int(hit[0])
    with opencv_video(recorded_video(info)) as video:
        plot_results(out, video, frames, variants, vis, usable, scale, fps, pick)
    toe_reference = np.min(raw[:, FEET, 1], axis=1)
    with (out / "frame_quality.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["frame","seconds","left_toe_visibility","right_toe_visibility",
                         "toe_reference_m","raw_shoulder_y_m","corrected_shoulder_y_m","clamped_joints"])
        for i, frame in enumerate(frames):
            writer.writerow([frame, frame / fps, *vis[i, FEET], toe_reference[i],
                             raw[i, SHOULDERS, 1].mean(), height[i, SHOULDERS, 1].mean(),
                             int((raw[i,:,1] < toe_reference[i]).sum())])
    report = dict(info, methods=METHODS, comparison_frame=int(frames[pick]), shoulder_scale_m=scale,
                  visibility_threshold=threshold, smoothing_window=window,
                  smoothing_method="centered moving average, original span edges",
                  frames_with_low_toe_visibility=int((~usable[:, FEET].all(axis=1)).sum()),
                  measurements=summarize(frames, variants, usable, scale))
    (out / "measurements.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
