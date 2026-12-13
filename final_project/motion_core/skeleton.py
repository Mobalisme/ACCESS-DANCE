"""Canonical skeleton = COCO-17 order (AIST++ native). MediaPipe-33 is mapped onto it."""
JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear",
          "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
J = {n: i for i, n in enumerate(JOINTS)}

BONES = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
         ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
         ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
         ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
         ("l_hip", "l_knee"), ("l_knee", "l_ankle"),
         ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
         ("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear")]
BONES = [(J[a], J[b]) for a, b in BONES]

UPPER = [J[n] for n in JOINTS[:11]]                       # head, shoulders, arms
LOWER = [J[n] for n in ("l_knee", "r_knee", "l_ankle", "r_ankle")]
# hips stay tracked in seated mode: they anchor the body frame

MEDIAPIPE33_TO_COCO17 = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
