"""ACCESS DANCE motion_core: one motion format for standing and seated dance.

    load (MediaPipe npz / AIST++ keypoints3d)  ->  Motion
    postprocess(motion)                         ->  uniform time grid, gaps filled, smoothed, canonical axes
    features(motion)                            ->  angles, speed, relations, range of motion, tempo, beat alignment
    save_motion / to_viewer_json                ->  .adm.npz (+ .json) and a compact JSON for the 3D viewer
"""
from .skeleton import JOINTS, BONES, UPPER, LOWER, J
from .motion import Motion, save_motion, load_motion
from .io import load_mediapipe_npz, load_aist_keypoints3d, load_web_clip
from .post import postprocess
from .features import features, summary, motion_tempo, beat_alignment
from .export import to_viewer_json

__version__ = "0.1.0"
