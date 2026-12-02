"""3. Compare identical source frames, wrists, toe visibility and arm lengths."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from access_dance_01_extract import opencv_video, import_script, read_raw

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


def spatial_evidence(out, image_path, label_path):
    with np.load(out / "spatial_comparison.npz", allow_pickle=False) as data:
        frames, fps, scale, usable, test = (data[k] for k in ("frame", "fps", "scale", "visible", "test"))
        variants = {k: data[k] for k in "DEFGHIJ" if k in data}
    info = json.loads((out / "source.json").read_text(encoding="utf-8"))
    results = {"actions": []}
    if label_path:
        with label_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                lo, hi = [int(row[k]) for k in ("clip_start_frame_inclusive", "clip_end_frame_exclusive")]
                inside = (frames >= lo) & (frames < hi) & test
                if not inside.any():
                    continue
                for j in (15,16):
                    ok = inside & usable[:, j]
                    if ok.sum() < .8 * (hi-lo):
                        continue
                    pair = ok[:-1] & ok[1:] & (np.diff(frames)==1)
                    by_method = {}
                    for k, p in variants.items():
                        delta = np.diff(p[:, j], axis=0)[pair]
                        extent = np.ptp(p[ok, j], axis=0)*scale*100
                        by_method[k] = {"extent_xyz_cm": extent.tolist(),
                                        "peak_speed_cm_s": float(np.linalg.norm(delta, axis=1).max()*scale*100*fps) if pair.any() else None}
                    results["actions"].append({"label": row["manual_label"], "clip_id":row["clip_id"],
                                               "start":lo, "end_exclusive":hi, "joint":j,
                                               "valid":int(ok.sum()), "methods":by_method})
    if image_path:
        wh = info.get("image_size_wh")
        if wh is None:
            with opencv_video(Path(info["video"])) as path:
                cap = cv2.VideoCapture(str(path))
                wh = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
        if min(wh) <= 0:
            raise ValueError("An image size is required to measure pixel errors.")
        with np.load(image_path, allow_pickle=False) as obs:
            joint_frames, vi, pi = np.intersect1d(frames, obs["frame"], return_indices=True)
            xy = obs["landmarks"][pi].copy()
        image_size = np.array(wh)
        torso = [11, 12, 23, 24]
        arms = [13,14,15,16]
        finite = np.isfinite(xy).all(axis=2)
        xy[:, :, :2] *= image_size
        torso_ok = finite[:, torso].all(axis=1) & (xy[:, torso, 2] >= .8).all(axis=1)
        xy0 = xy[:, torso, :2].mean(axis=1)
        step = np.linalg.norm(np.diff(xy0, axis=0), axis=1)
        consecutive = torso_ok[:-1] & torso_ok[1:] & (np.diff(joint_frames) == 1)
        ranked = np.argsort(np.where(consecutive, step, -1))[-8:][::-1]
        result = {"shared_frames": len(joint_frames), "torso_valid": int(torso_ok.sum()),
                  "largest_2d_torso_jumps": [{"frame":int(joint_frames[i+1]), "px":float(step[i])}
                                             for i in ranked if consecutive[i]]}
        results["tracking"] = result
        raw_xy = variants["D"][vi][:, :, :2] * [1, -1]
        x0 = raw_xy[:, torso].mean(axis=1)
        ax = raw_xy[:, torso] - x0[:, None]
        ay = xy[:, torso, :2] - xy0[:, None]
        den = (ax**2).sum(axis=(1,2))
        slope = np.sum(ax*ay, axis=(1,2))/np.maximum(den, 1e-9)
        mask = (torso_ok & test[vi] & (slope>0))[:,None] & (xy[:, arms,2]>=.8) & usable[vi][:, arms]
        reprojection = {}
        for k,p in variants.items():
            estimated = (p[vi][:, arms,:2]*[1,-1] - x0[:,None])*slope[:,None,None] + xy0[:,None]
            error = np.linalg.norm(estimated-xy[:,arms,:2], axis=2)[mask]
            reprojection[k] = float(np.sqrt(np.mean(error**2))) if len(error) else None
        results["weak_projection"] = {"samples":int(mask.sum()), "rmse_px":reprojection,
                                       "fit":"per-frame torso scale/translation in 2D, same fit for all methods; target is estimated 2D"}
    (out/"spatial_evidence.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{out}: {len(results['actions'])} action/wrist rows; {results.get('weak_projection', {})}")


UPPER_EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24)]


def overlay_pose(image, landmarks):
    h,w = image.shape[:2]
    pts = np.rint(landmarks[:,:2]*[w,h]).astype(int)
    for a,b in UPPER_EDGES:
        if min(landmarks[a,2],landmarks[b,2]) >= .5:
            cv2.line(image,tuple(pts[a]),tuple(pts[b]),(193,240,23),3,cv2.LINE_AA)
    for j in [11,12,13,14,15,16,23,24]:
        if landmarks[j,2] >= .5:
            cv2.circle(image,tuple(pts[j]),4,(26,48,201),-1,cv2.LINE_AA)
    return image


def action_demo(run_dir, video, marks, results_dir, review_path):
    from access_dance_02_postprocess import action_intervals
    pose,motion = [json.loads((results_dir/f"predictions{s}.json").read_text()) for s in ("","_motion")]
    if not pose or [(r["start"],r["end"]) for r in pose] != [(r["start"],r["end"]) for r in motion]:
        raise ValueError("The prediction files must cover the same nonempty windows.")
    center = np.array([(r["start"]+r["end"]-1)/2 for r in pose])
    references = {(r["start"],r["end"]):r["manual_label"] for r in action_intervals(review_path)} if review_path else {}
    with np.load(marks) as data:
        landmarks = dict(zip(data["frame"],data["landmarks"]))
    with np.load(run_dir/"spatial_comparison.npz") as data:
        fps = float(data["fps"])
        points = {k:data[k]*float(data["scale"])*100 for k in ("D","H")}
        row_id = {int(f):i for i,f in enumerate(data["frame"])}
    out = results_dir/"ACCESS_DANCE_Predictions.mp4"
    with opencv_video(video) as cap_path:
        cap = cv2.VideoCapture(str(cap_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.2 or total <= max(landmarks):
            raise ValueError("Use the same frame-aligned video and frame rate as extraction.")
        enc = cv2.VideoWriter(str(out),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*"H264"),fps,(1120,720))
        if not enc.isOpened():
            enc = cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1120,720))
        if not enc.isOpened():
            raise RuntimeError("Could not open an MP4 encoder.")
        def label(img, text, xy, size=.6, color=(224,232,236), thick=1):
            cv2.putText(img,text,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,thick,cv2.LINE_AA)
        try:
            for f in range(total):
                ok,frame = cap.read()
                if not ok:
                    raise ValueError(f"Source video ended at frame {f} of {total}.")
                if f in landmarks:
                    overlay_pose(frame, landmarks[f])
                board = np.full((720,1120,3),(36,30,23),np.uint8)
                ratio = min(473/frame.shape[1],676/frame.shape[0])
                frame = cv2.resize(frame,None,fx=ratio,fy=ratio)
                y,x = (720-frame.shape[0])//2, (494-frame.shape[1])//2
                board[y:y+frame.shape[0],x:x+frame.shape[1]]=frame
                label(board,"ACCESS DANCE   /   UNSEEN VIDEO",(508,56),.83,(185,230,63),2)
                label(board,f"Frame {f:03}   |   {f/fps:05.2f} s   |   {fps:g} fps",(510,95))
                k = int(np.argmin(abs(center-f)))
                a,b = pose[k],motion[k]
                active = a["start"] <= f < a["end"]
                ref = references.get((a["start"],a["end"]),"Unreviewed")
                if active:
                    cv2.rectangle(board,(x,y+frame.shape[0]-47),(x+frame.shape[1],y+frame.shape[0]),(47,42,32),-1)
                    label(board,"PRED  "+b["predicted"],(x+14,y+frame.shape[0]-15),.72,(185,230,63),2)
                    label(board,f"Model input   f{a['start']:03} - f{a['end']-1:03}  (offline)",(510,145))
                    label(board,"Visual reference   "+ref,(510,181),.67)
                    label(board,"POSE MLP",(510,230),.58,(175,179,174))
                    label(board,f"{a['predicted']}    {a['score']:.2f}",(510,267),.94,(184,193,246),2)
                    label(board,"MOTION MLP   /   relative to first pose",(510,317),.58,(175,179,174))
                    label(board,f"{b['predicted']}    {b['score']:.2f}",(510,357),1.02,(185,230,63),2)
                    for j,(name,v) in enumerate(b["probabilities"].items()):
                        yy=400+j*28
                        label(board,name,(510,yy),.52)
                        cv2.rectangle(board,(650,yy-10),(950,yy),(75,71,65),-1)
                        cv2.rectangle(board,(650,yy-10),(650+round(300*v),yy),(160,208,72),-1)
                        label(board,f"{v:.2f}",(974,yy),.52)
                else:
                    label(board,"No complete window at this frame",(510,190),.68)
                label(board,"Front  X/Y",(510,537),.5)
                label(board,"Side  Z/Y",(791,537),.5)
                if f in row_id:
                    for bkg,axes in [(640,[0,1]),(904,[2,1])]:
                        for method,color in [("D",(105,150,235)),("H",(170,230,83))]:
                            pose2=points[method][row_id[f]][:,axes]*[1.75,-1.75]+[bkg,588]
                            for u,v in UPPER_EDGES:
                                cv2.line(board,tuple(pose2[u].astype(int)),tuple(pose2[v].astype(int)),color,2,cv2.LINE_AA)
                label(board,"D  shoulder-centered     H  adaptive + bone constraint",(510,680),.49)
                enc.write(board)
        finally:
            cap.release()
            enc.release()
    print(f"{out} | {total} frames | {len(pose)} prediction windows | {len(references)} reviewed intervals")


def action_figures(run_dir, video, marks, results_dir, chair_video, chair_marks):
    """Generate evidence from recorded frames and the exact intermediate tensors used by J."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import RegularPolygon
    from access_dance_02_postprocess import hex_prism_keys, refine_depth
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False})
    ink, teal, orange = "#203246","#007f78","#c66628"
    out = results_dir
    with np.load(run_dir/"spatial_comparison.npz") as a:
        sc = float(a["scale"])*100
        raw, fixed = a["D"]*sc, a["H"]*sc
        frames, usable, test = a["frame"], a["visible"], a["test"]
        j_saved = a["J"][:,:,2]*sc
    with np.load(run_dir/"comparison.npz") as a:
        vis = a["visibility"]
    with np.load(marks) as a:
        obs = dict(zip(a["frame"],a["landmarks"]))
    with np.load(chair_marks) as a:
        chair_obs = dict(zip(a["frame"],a["landmarks"]))
    wheel_cap = cv2.VideoCapture(str(video))
    chair_still = chair_video.suffix.lower() == ".png"
    chair_cap = (cv2.imdecode(np.fromfile(chair_video,dtype=np.uint8),cv2.IMREAD_COLOR)
                 if chair_still else cv2.VideoCapture(str(chair_video)))
    if not wheel_cap.isOpened() or chair_cap is None or (not chair_still and not chair_cap.isOpened()):
        raise ValueError("The wheelchair and chair source videos must be readable.")
    def get(cap,f,landmarks=None):
        if isinstance(cap,np.ndarray):
            ok,bgr = (f == 0),cap.copy()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(f))
            ok,bgr=cap.read()
        if not ok:
            raise ValueError(f"Missing video frame {f}")
        if landmarks is not None:
            overlay_pose(bgr,landmarks[f])
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    def photo(ax,img,title):
        ax.imshow(img); ax.set_title(title,fontsize=12,loc="left",fontweight="bold",color=ink)
        ax.axis("off")
    def save(fig,name):
        fig.savefig(out/name,dpi=145,bbox_inches="tight",pad_inches=.055,facecolor="white")
        plt.close(fig)
    try:
        fig,ax=plt.subplots(1,2,figsize=(8.8,4.2),gridspec_kw={"width_ratios":[.85,1.25]},layout="constrained")
        photo(ax[0],get(wheel_cap,163,obs),"Wheelchair  /  f163")
        ch=get(chair_cap,0,chair_obs); nose=chair_obs[0][0,:2]*[ch.shape[1],ch.shape[0]]
        photo(ax[1],ch,"Chair video  /  f000")
        ax[1].scatter(*nose,s=240,facecolor="none",edgecolor="#fdd142",linewidth=2.8)
        ax[1].annotate("Estimated nose",xy=nose,xytext=(12,26),color="white",
                       bbox={"facecolor":"#263541","pad":3},arrowprops={"arrowstyle":"->","color":"#ffdb49","lw":2})
        save(fig,"source_evidence.jpg")
        res=json.loads((run_dir/"spatial_results.json").read_text())
        ref=np.array(res["calibration_length_cm"])
        trace={}
        refine_depth(raw,frames,vis,usable,ref,depth_layer=5.,trace=trace)
        ids,z,cost,winner=trace[16]
        use=(winner>=4)&test[ids]
        candidates=np.flatnonzero(use)
        t=int(candidates[np.argmax(abs(z[candidates,0]-z[candidates,winner[candidates]]))])
        i=ids[t]; f=int(frames[i]); pick=int(winner[t])
        if not np.isclose(z[t,pick],j_saved[i,16],atol=.005):
            raise ValueError("Trace and saved J disagree.")
        cells=hex_prism_keys(raw[test & usable[:,16],16],5.,5.)
        keys,counts=np.unique(cells[:,:2],axis=0,return_counts=True)
        pitch=5*np.sqrt(2/np.sqrt(3)); rad=pitch/np.sqrt(3)
        fig,ax=plt.subplots(1,3,figsize=(13.0,3.45),layout="constrained")
        for (q,r),count in zip(keys,counts):
            xy=(pitch*(q+r/2),pitch*np.sqrt(3)/2*r)
            ax[0].add_patch(RegularPolygon(xy,6,radius=rad,orientation=0,
                             facecolor=plt.cm.Blues(.16+.78*count/counts.max()),edgecolor="#526982",lw=.7))
        ax[0].autoscale_view();ax[0].set_aspect("equal");ax[0].plot(*raw[i,16,:2],marker="*",ms=13,color=orange)
        ax[0].set(xlabel="X  (cm)",ylabel="Y  (cm)",title="1   Right wrist occupancy")
        ax[0].text(.02,.02,"Darker = more frames",transform=ax[0].transAxes,fontsize=9)
        valid=np.isfinite(cost[t])
        unique=[]
        for col in np.flatnonzero(valid):
            if not any(np.isclose(z[t,col],z[t,p]) for p in unique):
                unique.append(col)
        zz=z[t,unique]; cs=cost[t,unique]
        for col,zzval,cv in zip(unique,zz,cs):
            color=teal if np.isclose(zzval,z[t,pick]) else (orange if col>=4 else "#66798a")
            ax[1].scatter(zzval,cv,s=60,c=color,zorder=3)
        ax[1].set_yscale("log");ax[1].set(xlabel="Candidate Z  (cm)",ylabel="Weighted cost  (cm², log)",
                    title=f"2   Candidate scores  /  f{f}")
        ax[1].annotate(f"Selected {z[t,pick]:.1f} cm",xy=(z[t,pick],cost[t,pick]),
                        xytext=(.36,.32),textcoords="axes fraction",arrowprops={"arrowstyle":"->","color":teal},color=teal)
        ax[1].grid(axis="y",alpha=.2)
        for dim,tag,color in [(None,"D observed",orange),(pick,"J selected",teal)]:
            pts=raw[i,[12,14,16]].copy()
            if dim is not None: pts[-1,2]=z[t,dim]
            ax[2].plot(pts[:,2],pts[:,1],"o-",color=color,label=tag,lw=2,alpha=.9)
        for zzval in zz:ax[2].scatter(zzval,raw[i,16,1],marker="|",c="#394c68",s=65)
        ax[2].set(xlabel="Depth Z  (cm)",ylabel="Height Y  (cm)",title="3   Shoulder / elbow / wrist")
        ax[2].legend(fontsize=9);ax[2].grid(alpha=.2)
        save(fig,"candidate_evidence.jpg")
        (out/"candidate_trace.json").write_text(json.dumps({"frame":f,"joint":16,"z_cm":zz.tolist(),
              "cost_cm2":cs.tolist(),"winner_z_cm":float(z[t,pick]),"winner_cost_cm2":float(cost[t,pick]),
              "xy_cells":len(keys),"xyz_cells":len(np.unique(cells,axis=0)),
              "example_rule":"largest J adjustment among evaluation frames selecting an extra layer center"},indent=2))
        selected=[155,163,172]
        fig=plt.figure(figsize=(12.2,4.58),layout="constrained")
        grid=fig.add_gridspec(2,3,height_ratios=[1.25,1])
        for j,f in enumerate(selected):
            ax=fig.add_subplot(grid[0,j]);im=get(wheel_cap,f,obs)
            photo(ax,im[80:455,68:432],f"  {chr(65+j)}   f{f}   /   {f/25:.2f} s")
        roi=(frames>=155)&(frames<=172)
        for dim,name in enumerate("XYZ"):
            ax=fig.add_subplot(grid[1,dim])
            for data,clr,tag,sty in [(raw,orange,"D","--"),(fixed,teal,"H","-")]:
                ax.plot(frames[roi],data[roi,16,dim],sty,lw=2,c=clr,label=tag)
            for j,f in enumerate(selected):
                ax.axvline(f,c="#919daa",lw=.8,alpha=.7)
                ax.text(f,.96,chr(65+j),transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=9,
                        bbox={"facecolor":"white","edgecolor":"none","pad":.4})
            ax.margins(x=.07,y=.25);ax.set(xticks=selected,xlabel="Video frame",ylabel=f"{name}  (cm)")
            if dim==0:ax.legend(fontsize=9,loc="lower left",ncol=2)
            ax.grid(axis="y",alpha=.2)
        save(fig,"synchronized_xyz.jpg")
        rr=json.loads((out/"classification.json").read_text())["experiments"]
        ex=next(row for row in rr if row["method"]=="D" and row["representation"]=="motion" and row["seed"]==11)
        baseline=rr[0]
        fig,aa=plt.subplots(1,3,figsize=(12.4,3.4),gridspec_kw={"width_ratios":[1.35,1,1]},layout="constrained")
        for idx,(method,rep,tag) in enumerate([("D","pose","D pose"),("J","pose","J pose"),("D","motion","D motion")]):
            vals=[sum(v["reference"]==v["predicted"] for v in e["unseen_review"]) for e in rr if e["method"]==method and e["representation"]==rep]
            aa[0].scatter(idx+np.array([-.13,0,.13]),vals,c=["#8d9eb0",teal,orange],s=50,zorder=3)
        aa[0].set(xticks=[0,1,2],xticklabels=["D pose","J pose","D motion"],xlim=(-.5,2.5),ylim=(-.6,10.8),
                  yticks=[0,2,4,6,8,10],ylabel="Matches / 10 Side Lean windows",title="Same wheelchair video")
        aa[0].grid(axis="y",alpha=.2)
        for ix,clr,ss in zip([0,1,2],["#8d9eb0",teal,orange],[11,29,47]):
            aa[0].scatter([],[],color=clr,label=str(ss))
        aa[0].legend(ncol=3,title="Training seed",fontsize=8,loc="upper center",columnspacing=.7)
        for ax,f in zip(aa[1:],[163,383]):
            row=next(w for w in ex["unseen_review"] if w["start"]<=f<w["end"])
            base=next(w for w in baseline["unseen_review"] if w["start"]<=f<w["end"])
            photo(ax,get(wheel_cap,f,obs)[85:455,42:455],f"f{f}  /  Ref. Side Lean")
            ax.text(.01,-.08,f"Pose     {base['predicted']}  {base['score']:.2f}\nMotion  {row['predicted']}  {row['score']:.2f}",
                    transform=ax.transAxes,fontsize=11,color=ink,va="top")
        save(fig,"classification_evidence.jpg")
    finally:
        wheel_cap.release()
        if not chair_still:
            chair_cap.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--frame", type=int, help="Original video frame index")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--action-summary", action="store_true", help="Print measured action outcomes and label definitions")
    mode.add_argument("--action-figures", type=Path, metavar="MODEL_RESULTS")
    parser.add_argument("--chair-video", type=Path)
    parser.add_argument("--chair-marks", type=Path)
    mode.add_argument("--action-demo", type=Path, metavar="MODEL_RESULTS")
    mode.add_argument("--viser", action="store_true", help="Open instructor's raw 3D viewer")
    mode.add_argument("--summary", action="store_true", help="Verify saved NPZ files and print measurements")
    mode.add_argument("--experiments", action="store_true", help="Recompute window, motion-range and missing-wrist experiments")
    mode.add_argument("--image-grid", action="store_true", help="Fit and evaluate the image reconstruction kernels")
    mode.add_argument("--motion-map", action="store_true", help="Map visible wrist tracks to occupancy and six XY directions")
    mode.add_argument("--spatial-evidence", action="store_true", help="Audit XYZ by action and image agreement")
    parser.add_argument("--labels", type=Path, help="With --spatial-evidence, use reviewed action intervals")
    parser.add_argument("--image-landmarks", type=Path, help="With --spatial-evidence, include 2D landmarks")
    parser.add_argument("--video", type=Path, help="With --image-grid, recompute statistics from the input video")
    args = parser.parse_args(argv)
    out = args.run_dir
    if args.action_summary:
        if out is None:
            parser.error("Specify the directory containing classification.json.")
        results = json.loads((out/"classification.json").read_text(encoding="utf-8"))
        for name, action_id in results["labels"].items():
            count = sum(r["manual_label"] == name for r in results["train"])
            print(f"{action_id}  {name:<12}  {count} training intervals")
        for row in results["experiments"]:
            counts = []
            for key in ("same_source_loo","unseen_review"):
                observations = row[key]
                hits = sum(r["reference"] == r["predicted"] for r in observations)
                counts.append(f"{hits}/{len(observations)}")
            print(f"{row['method']} {row['representation']:<6} seed {row['seed']}: within-source {counts[0]}, external Side Lean {counts[1]}")
        return
    if out is None:
        candidates = default_analysis() if args.summary or args.experiments or args.image_grid or args.motion_map else []
        if len(candidates) != 1:
            parser.error("Specify the analysis directory containing comparison.npz and raw_keypoints.npz.")
        out = candidates[0]
    if args.action_figures:
        if not all((args.video,args.image_landmarks,args.chair_video,args.chair_marks)):
            parser.error("--action-figures requires both videos and both image landmark files.")
        action_figures(out,args.video,args.image_landmarks,args.action_figures,args.chair_video,args.chair_marks)
        return
    if args.action_demo:
        if not args.video or not args.image_landmarks:
            parser.error("--action-demo requires --video and --image-landmarks. --labels is optional.")
        action_demo(out,args.video,args.image_landmarks,args.action_demo,args.labels)
        return
    if args.video and not args.image_grid:
        parser.error("--video is used with --image-grid or --action-demo.")
    if args.spatial_evidence:
        spatial_evidence(out, args.image_landmarks, args.labels)
        return
    if args.image_grid:
        image_grid_experiment(out, args.video)
        return
    if args.motion_map:
        motion_map(out)
        return
    info = json.loads((out / "source.json").read_text(encoding="utf-8"))
    args.comparison = out / "comparison.npz"
    args.course = Path(info["course"])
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
    with opencv_video(Path(info["video"])) as video:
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
