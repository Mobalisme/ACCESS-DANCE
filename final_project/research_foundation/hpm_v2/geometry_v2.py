"""Compare image-plane and world motion in the three audited actions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from model_v2 import JOINTS
from experiment import source_data, write_csv
from audit_geometry import forearm_intersection


def span(values):
    return [float(min(values)), float(max(values))] if values else None


def arm_data(pose, valid, ids):
    if not all(valid[j] for j in ids):
        return [None] * 3
    a, b, c = pose[ids]
    upper, lower = a-b, c-b
    arc = np.linalg.norm(upper)+np.linalg.norm(lower)
    direct = np.linalg.norm(c-a)
    denom = np.linalg.norm(upper)*np.linalg.norm(lower)
    return direct, arc, math.degrees(math.acos(np.clip(upper @ lower / max(denom,1e-8),-1,1)))


def pairs(pose, valid):
    results = []
    for a, b in [(0,2),(2,4)]:
        for c, d in [(1,3),(3,5)]:
            if valid[[a,b,c,d]].all():
                crossed, depth_delta = forearm_intersection(*pose[[a,b,c,d]])
                if crossed:
                    results.append((f"{a}-{b}:{c}-{d}", depth_delta))
    return results


def run(project, out):
    _, v3, _, entries, frames, xyz, confidence = source_data(project)
    with np.load(v3 / "reextracted_pose.npz") as data:
        plane = dict(zip(data["frames"].tolist(), data["plane"][:, JOINTS]))
    all_rows, summaries = [], []
    for row in entries:
        label = row["study_label"]
        if label not in ("Forward Reach", "Arm Cross", "Side Lean", "Side Reach"):
            continue
        take = (frames >= int(row["start_frame"])) & (frames < int(row["stop_frame_exclusive"]))
        data, visibility = xyz[take][:, JOINTS], confidence[take][:, JOINTS]
        scale = float(np.median(np.linalg.norm(data[:,0]-data[:,1], axis=-1)[(visibility[:,:2] >= .5).all(-1)]))
        audit = []
        for frame, world, conf in zip(frames[take], data/scale, visibility):
            valid = conf >= .5
            image = plane.get(int(frame))
            image_valid = image[:,3] >= .5 if image is not None else np.zeros(8,dtype=bool)
            image3 = image[:, :3] if image is not None else np.zeros_like(world)
            for_view, image_scale = image3, np.linalg.norm(image3[0]-image3[1])
            if image_scale > 1e-6:
                for_view = image3 / image_scale
            torso = world[:2].mean(0) - world[6:8].mean(0)
            left_ext = abs(world[4,0]-world[0,0]) if valid[[4,0]].all() else None
            right_ext = abs(world[5,0]-world[1,0]) if valid[[5,1]].all() else None
            world_cross, image_cross = pairs(world, valid), pairs(image3, image_valid)
            wrist_gap = np.linalg.norm(world[4]-world[5]) if valid[[4,5]].all() else None
            r = dict(segment_id=row["segment_id"], label=label, frame=int(frame),
                     torso_lean_deg=float(np.degrees(np.arctan2(torso[0],torso[1])))
                     if valid[[0,1,6,7]].all() else None,
                     left_lateral_SW=left_ext, right_lateral_SW=right_ext, wrist_gap_SW=wrist_gap,
                     image_segment_crossings="|".join(x[0] for x in image_cross),
                     world_xy_segment_crossings="|".join(x[0] for x in world_cross),
                     world_relative_depth_at_intersection_SW="|".join(
                         f"{x[1]:.4f}" for x in world_cross if x[1] is not None))
            for side, ids in (("left",[0,2,4]),("right",[1,3,5])):
                direct, arc, angle = arm_data(world, valid, ids)
                p_direct, p_arc, _ = arm_data(for_view, image_valid, ids)
                r.update({f"{side}_world_distance_SW": direct, f"{side}_world_bone_sum_SW": arc,
                          f"{side}_image_distance_SW": p_direct, f"{side}_image_bone_sum_SW": p_arc,
                          f"{side}_elbow_deg": angle, f"{side}_wrist_world_visibility": float(conf[ids[2]]),
                          f"{side}_wrist_2d_visibility": float(image[ids[2],3]) if image is not None else None,
                          f"{side}_wrist_depth_SW": float(world[ids[2],2]-world[ids[0],2])
                          if valid[ids].all() else None})
            audit.append(r)
        all_rows.extend(audit)
        def values(key):
            return [r[key] for r in audit if r[key] is not None]
        summaries.append(dict(
            segment=row["segment_id"], label=label, composite_annotation=row["composite"],
            frames=len(audit), image_cross_frames=sum(bool(a["image_segment_crossings"]) for a in audit),
            world_cross_frames=sum(bool(a["world_xy_segment_crossings"]) for a in audit),
            feature_spans={k: span(values(k)) for k in audit[0] if k.endswith(("_SW","_deg"))
                           and not k.startswith("world_relative")},
        ))
    write_csv(out / "failure_frame_features.csv", all_rows)
    (out / "failure_geometry.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.project, a.output)
