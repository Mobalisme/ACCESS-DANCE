"""Render actual frames, detector overlays, 3D and the legacy smoothing comparison."""

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from joint_geometry import SIDES, analyze, pose_valid


SELECTED = (12, 48, 144)
EDGES = ((11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24))


def draw_pose(ax, values, indices, world=False):
    for a, b in EDGES:
        if not (np.isfinite(values[[a,b]]).all() and (values[[a,b],3]>=.5).all()):
            continue
        chosen = a in indices and b in indices
        points = values[[a,b]]
        coords = points[:,[0,2,1]] if world else points[:,:2]
        ax.plot(*coords.T, color="#00906c" if chosen else "#d99441", marker="o", lw=3 if chosen else 1.6)


def read_frame(cap, frame):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    if not ok:
        raise ValueError(f"Could not decode frame {frame}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def render(video, path, project):
    with np.load(path / "pilot_pose.npz", allow_pickle=False) as blob:
        timestamps, frame_ids, plane, world = (blob[key] for key in ("seconds","frames","plane","world"))
    source = np.ones(len(frame_ids), dtype=int)
    features = analyze(world, plane, timestamps, source)["left"]
    course = project / "scripts/access_dance_02_postprocess.py"
    spec = importlib.util.spec_from_file_location("course_smoothing", course)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    corrected = world.copy()
    corrected[:, :, :3] = module.smooth(world[:, :, :3], frame_ids, pose_valid(world), 5)
    smooth = analyze(corrected, plane, timestamps, source)["left"]
    cap = cv2.VideoCapture(str(video))
    fig = plt.figure(figsize=(11.7,9), layout="constrained")
    grid = fig.add_gridspec(3,3,width_ratios=(1,1,1.55))
    panels = []
    try:
        for i, frame in enumerate(SELECTED):
            rgb = read_frame(cap, frame)
            ax = fig.add_subplot(grid[i,0])
            ax.imshow(rgb)
            ax.axis("off")
            ax.set_title(f"Frame {frame} · {timestamps[frame]:.3f} s")
            ax = fig.add_subplot(grid[i,1])
            ax.imshow(rgb)
            ax.set(xlim=(0,rgb.shape[1]), ylim=(rgb.shape[0]*.67,0))
            draw_pose(ax, plane[frame], SIDES["left"])
            ax.axis("off")
            ax.set_title(f"2D projection · {features['angle_2d_deg'][frame]:.1f}°")
            ax = fig.add_subplot(grid[i,2], projection="3d")
            draw_pose(ax, world[frame], SIDES["left"], world=True)
            ax.set(xlim=(-.48,.48),ylim=(-.50,.20),zlim=(-.12,.65),
                   xlabel="X (m)",ylabel="Z (m)",zlabel="Y (m)",
                   xticks=[-.4,-.2,0,.2,.4],yticks=[-.4,-.2,0,.2],zticks=[0,.2,.4,.6])
            ax.view_init(17,-63)
            ax.set_box_aspect((1.32,.95,1))
            ax.tick_params(labelsize=7,pad=0)
            ax.set_title(f"3D estimate · {features['elbow_angle_deg'][frame]:.1f}°  /  extension {features['extension_ratio'][frame]:.3f}",fontsize=10)
            panels.append({k: float(features[k][frame]) for k in ("elbow_angle_deg","angle_2d_deg","extension_ratio",
                "elbow_axis_distance_sw","shoulder_wrist_m","elbow_velocity_deg_s","projected_chain_sw")} |
                {"frame":frame,"time_s":float(timestamps[frame]),"wrist_xy_px":features["image_xy_px"][frame,2].tolist(),
                 "elbow_body_sw":features["elbow_body_sw"][frame].tolist(),"wrist_body_sw":features["wrist_body_sw"][frame].tolist()})
    finally:
        cap.release()
    fig.suptitle("Mirrored calibration video | free arm highlighted · model-estimated 3D",fontsize=16)
    fig.savefig(path/"pilot_same_frame.png",dpi=145)
    plt.close(fig)

    # End-of-clip motion blur and framing changes are retained but excluded from this summary.
    last = 193
    vel = features["elbow_velocity_deg_s"][1:last+1]
    smooth_vel = smooth["elbow_velocity_deg_s"][1:last+1]
    fig, ax = plt.subplots(2,1,figsize=(11,5.3),sharex=True,layout="constrained")
    for panel, field, label in ((ax[0],"elbow_angle_deg","Elbow angle (°)"),
                                (ax[1],"elbow_velocity_deg_s","Angular velocity (°/s)")):
        panel.plot(timestamps,features[field],color="#007a60",label="Raw estimate")
        panel.plot(timestamps,smooth[field],color="#de8638",label="Legacy 5-frame mean",alpha=.85)
        panel.axvspan(timestamps[last+1],timestamps[-1],color="#dbdcdf",alpha=.55,label="End framing changed")
        for idx in SELECTED:
            panel.axvline(timestamps[idx],color="#88948e",lw=.8,ls=":")
        panel.set_ylabel(label)
        panel.grid(alpha=.22)
    ax[0].legend(loc="upper right")
    ax[1].set_xlabel("Decoded video time (s)")
    fig.savefig(path/"pilot_angle_timeline.png",dpi=145)
    plt.close(fig)
    data = dict(mirrored_side="free arm on screen right; detector left", chosen_frames=panels, summary_excludes_frames_from=last+1,
                raw_abs_velocity_p95=float(np.nanpercentile(np.abs(vel),95)),
                smoothed_abs_velocity_p95=float(np.nanpercentile(np.abs(smooth_vel),95)))
    (path/"selected_frames.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("analysis", type=Path)
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    args = p.parse_args()
    render(args.video, args.analysis, args.project)
