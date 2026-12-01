"""Record the original single-recording results and current annotation coverage."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from annotate import CONFIRMED, Dataset, HERE, read_csv, write_csv


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_report(project, output):
    study = project / "research_foundation"
    dataset = Dataset(project, HERE / "annotations/annotations.csv", HERE / "dataset/videos.csv")
    snapshot = dataset.state()
    coverage = snapshot["coverage"]
    write_csv(output / "coverage.csv", coverage, tuple(coverage[0]))

    segments = read_csv(study / "motion_labels_v3/segments.csv")
    evaluated = [r for r in segments if r["evaluation_status"] == "evaluate"]
    wanted = {f for row in evaluated for f in range(int(row["start_frame"]), int(row["stop_frame_exclusive"]))}
    with np.load(project / "analysis/comparison.npz", allow_pickle=False) as a:
        visibility = a["visibility"]
        quality = {
            "frames_with_saved_3d": len(a["frame"]),
            "camera_pose_visibility_threshold": .5,
            "raw_3d_either_wrist_below_threshold": int((visibility[:, 15:17] < .5).any(axis=1).sum()),
            "raw_3d_both_wrists_below_threshold": int((visibility[:, 15:17] < .5).all(axis=1).sum()),
            "raw_3d_any_shoulder_to_wrist_below_threshold": int((visibility[:, 11:17] < .5).any(axis=1).sum()),
        }
    with np.load(study / "motion_labels_v3/reextracted_pose.npz", allow_pickle=False) as poses:
        selected = set(poses["frames"].tolist())
        quality.update(frames_with_reextracted_2d=len(selected), evaluated_frames_requested=len(wanted),
                       evaluated_frames_without_reextracted_2d=len(wanted-selected))
    v2 = read_json(study / "hpm_v2/run/real_results.json")
    v3 = read_json(study / "hpm_v3/run/real_results.json")
    v4 = read_json(study / "hpm_v4/run/results.json")
    specs = (
        ("Baseline MLP", v2, "A_baseline_mlp"),
        ("Joint Relationship MLP", v3, "C_relationship_mlp"),
        ("HPM-Net V1", v3, "v1_hpm_gru"),
        ("HPM-Net V2 ordered concat", v3, "v2_ordered_concat"),
        ("V3 Hard Hex residual frozen", v3, "v3_residual_hard_frozen"),
        ("V3 Continuous Hex residual frozen", v3, "v3_residual_continuous_frozen"),
        ("V3 integrated frozen", v3, "v3_integrated_frozen"),
        ("V3 integrated joint training", v3, "v3_integrated_joint"),
        ("hpm_v4 folder HPM+GRU without mirror", v4, "I_hpm_gru__plain"),
        ("hpm_v4 folder HPM+GRU with mirror", v4, "I_hpm_gru__mirror"),
    )
    metrics = [dict(model=name, archived_key=key, **{
        k: report["runs"][key][k] for k in ("correct", "total", "accuracy", "macro_f1")
    }) for name, report, key in specs]
    write_csv(output / "legacy_metrics.csv", metrics, tuple(metrics[0]))
    audit = dict(
        source="clip_001", verified_independent_test_recordings=0,
        reviewed_segments=len(evaluated), excluded_for_review=len(segments)-len(evaluated),
        development_recording_groups=len({r["recording_group_id"] for r in evaluated}),
        development_time_groups=len({r["choreography_group"] for r in evaluated}),
        observed_classes=sorted(set(r["study_id"] for r in evaluated)),
        current_annotation_status=dict(Counter(r["annotation_status"] for r in snapshot["annotations"])),
        current_confirmed_annotations=sum(r["annotation_status"] in CONFIRMED for r in snapshot["annotations"]),
        quality=quality,
    )
    (output / "legacy_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(evaluated)} evaluated segments, {len(segments)-len(evaluated)} review-only candidates")
    print(f"{quality['frames_with_saved_3d']} saved 3D frames, {len(selected)} re-extracted 2D frames")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, default=HERE.parent)
    cli.add_argument("--output", type=Path, default=HERE / "report")
    args = cli.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    build_report(args.project, args.output)
