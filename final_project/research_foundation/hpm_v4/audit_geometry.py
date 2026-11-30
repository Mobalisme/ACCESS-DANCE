"""Measure raw pose evidence and invariance of the existing normalization."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiment import AUDIT_LABELS, read, source_data, write_csv


def cosine_angle(a, b):
    length = np.linalg.norm(a) * np.linalg.norm(b)
    if length < 1e-6:
        return None
    return math.degrees(math.acos(float(np.clip(a @ b / length, -1, 1))))


def forearm_intersection(l, lw, r, rw):
    u, v = lw-l, rw-r
    system = np.column_stack([u[:2], -v[:2]])
    if abs(np.linalg.det(system)) < 1e-7:
        return False, None
    a, b = np.linalg.solve(system, (r-l)[:2])
    if 0 <= a <= 1 and 0 <= b <= 1:
        return True, float(l[2]+a*u[2]-r[2]-b*v[2])
    return False, None


def pair(values):
    if not values:
        return None
    return [round(float(x), 5) for x in (min(values), max(values))]


def run(project, out):
    _, v3, _, entries, frames, xyz, visibility = source_data(project)
    old = {row["segment_id"]: row["predicted"] for row in read(v3 / "predictions.csv")
           if row["method"] == "anatomical_temporal_mirror_ridge"}
    # v3 uses an independently extracted image-plane pose for visual checks.
    with np.load(v3 / "reextracted_pose.npz", allow_pickle=False) as lab:
        plane = dict(zip(lab["frames"].tolist(), lab["plane"]))
    rows, segments = [], []
    for entry in entries:
        if entry["study_label"] not in AUDIT_LABELS:
            continue
        start, stop = int(entry["start_frame"]), int(entry["stop_frame_exclusive"])
        take = (frames >= start) & (frames < stop)
        good_anchor = (visibility[take, 11:13] >= .5).all(1)
        width = float(np.median(np.linalg.norm(xyz[take, 11]-xyz[take, 12], axis=1)[good_anchor]))
        segment_rows = []
        for frame, pose, vis in zip(frames[take], xyz[take], visibility[take]):
            left, right = pose[[11, 12]]
            wl, wr = pose[[15, 16]]
            el, er = pose[[13, 14]]
            hc = pose[[23, 24]].mean(axis=0)
            sc = pose[[11, 12]].mean(axis=0)
            torso = sc-hc
            axis = left-right
            body_x = axis / max(np.linalg.norm(axis), 1e-8)
            normalized = (pose-sc) / width
            pelvis_centered = pose-hc
            torso_after = normalized[[11, 12]].mean(axis=0)-normalized[[23, 24]].mean(axis=0)
            torso_pelvis = pelvis_centered[[11,12]].mean(axis=0)-pelvis_centered[[23,24]].mean(axis=0)
            lean = math.degrees(math.atan2(torso[0], torso[1]))
            lean_after = math.degrees(math.atan2(torso_after[0], torso_after[1]))
            lean_pelvis = math.degrees(math.atan2(torso_pelvis[0], torso_pelvis[1]))
            yaw = math.degrees(math.atan2(axis[2], axis[0]))
            new_axis = normalized[11]-normalized[12]
            yaw_after = math.degrees(math.atan2(new_axis[2], new_axis[0]))
            valid_torso = bool(np.all(vis[[11, 12, 23, 24]] >= .5))
            valid_l = bool(np.all(vis[[11, 13, 15]] >= .5))
            valid_r = bool(np.all(vis[[12, 14, 16]] >= .5))
            intersects, dz = forearm_intersection(el, wl, er, wr) if valid_l and valid_r else (None, None)
            p2 = plane.get(int(frame))
            screen_cross = None
            if p2 is not None and np.all(p2[[13,14,15,16],3] >= .5):
                screen_cross, _ = forearm_intersection(*p2[[13,15,14,16],:3])
            left_x, right_x = (wl-sc) @ body_x, (wr-sc) @ body_x
            arm_l, arm_r = (wl-left) / width, (wr-right) / width
            rec = dict(segment_id=entry["segment_id"], label=entry["study_label"],
                       frame=int(frame), old_predicted=old.get(entry["segment_id"], ""),
                       shoulder_width_m=width, left_wrist_visibility=float(vis[15]),
                       right_wrist_visibility=float(vis[16]), left_arm_valid=valid_l, right_arm_valid=valid_r,
                       left_dx=float(arm_l[0]) if valid_l else None, left_dy=float(arm_l[1]) if valid_l else None,
                       left_dz=float(arm_l[2]) if valid_l else None,
                       right_dx=float(arm_r[0]) if valid_r else None, right_dy=float(arm_r[1]) if valid_r else None,
                       right_dz=float(arm_r[2]) if valid_r else None,
                       left_elbow_angle_deg=cosine_angle(left-el, wl-el) if valid_l else None,
                       right_elbow_angle_deg=cosine_angle(right-er, wr-er) if valid_r else None,
                       left_wrist_local_x=float(left_x/width) if valid_l else None,
                       right_wrist_local_x=float(right_x/width) if valid_r else None,
                       wrist_signed_order=float((left_x-right_x)/width) if valid_l and valid_r else None,
                       forearms_intersect_world_xy=intersects, intersect_depth_delta_m=dz,
                       forearms_intersect_detected_image=screen_cross, torso_valid=valid_torso,
                       torso_x=float(torso[0]) if valid_torso else None,
                       torso_y=float(torso[1]) if valid_torso else None,
                       torso_z=float(torso[2]) if valid_torso else None,
                       lean_original_deg=lean if valid_torso else None,
                       lean_pelvis_origin_deg=lean_pelvis if valid_torso else None,
                       lean_shoulder_origin_deg=lean_after if valid_torso else None,
                       shoulder_yaw_deg=yaw if valid_torso else None,
                       shoulder_yaw_normalized_deg=yaw_after if valid_torso else None)
            segment_rows.append(rec)
        def observed(field):
            return [r[field] for r in segment_rows if r[field] is not None]

        segments.append(dict(
            segment_id=entry["segment_id"], label=entry["study_label"], old_predicted=old.get(entry["segment_id"]),
            frames=len(segment_rows), left_arm_reliable=sum(r["left_arm_valid"] for r in segment_rows),
            right_arm_reliable=sum(r["right_arm_valid"] for r in segment_rows),
            left_z_range=pair(observed("left_dz")), right_z_range=pair(observed("right_dz")),
            left_elbow_range=pair(observed("left_elbow_angle_deg")),
            right_elbow_range=pair(observed("right_elbow_angle_deg")),
            depth_change_first_to_last_SW={
                arm: round(vals[-1]-vals[0], 5) if len(vals) >= 2 else None
                for arm in ("left", "right") for vals in [observed(f"{arm}_dz")]
            },
            bilateral_midline_cross_frames=sum(
                r["left_wrist_local_x"] < 0 < r["right_wrist_local_x"]
                for r in segment_rows if r["wrist_signed_order"] is not None),
            projected_intersection_frames=sum(r["forearms_intersect_world_xy"] is True for r in segment_rows),
            intersection_depth_range_m=pair(observed("intersect_depth_delta_m")),
            detected_image_intersection_frames=sum(r["forearms_intersect_detected_image"] is True for r in segment_rows),
            lean_range_deg=pair(observed("lean_original_deg")),
            lean_origin_max_delta_deg=max((abs(r["lean_original_deg"]-r["lean_shoulder_origin_deg"])
                                           for r in segment_rows if r["torso_valid"]), default=None),
            yaw_origin_max_delta_deg=max((abs(r["shoulder_yaw_deg"]-r["shoulder_yaw_normalized_deg"])
                                          for r in segment_rows if r["torso_valid"]), default=None),
        ))
        rows.extend(segment_rows)
    write_csv(out / "geometry_by_frame.csv", rows)
    (out / "geometry_summary.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(segments, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.project, args.output)
