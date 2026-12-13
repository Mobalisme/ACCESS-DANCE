"""CLI.
  python -m motion_core build --mediapipe data\\capture_keypoints\\X.npz --posture seated --out data\\motion\\X
  python -m motion_core build --aist data\\public_datasets\\aistpp\\keypoints3d\\gBR_sBM_cAll_d04_mBR0_ch01.pkl --out data\\motion\\aist_...
  python -m motion_core summary data\\motion\\X           (reads X.adm.npz/.json)
Options for build: --bpm 120 --offset 0.0 --chair wheelchair --fps 30 --viewer (also writes X.viewer.json)
"""
import argparse, json
from . import load_mediapipe_npz, load_aist_keypoints3d, load_web_clip, postprocess, save_motion, load_motion, summary, to_viewer_json


def main():
    ap = argparse.ArgumentParser(prog="motion_core")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--mediapipe"); src.add_argument("--aist"); src.add_argument("--web", help="clip .json saved by web/index.html")
    b.add_argument("--out", required=True)
    b.add_argument("--posture", choices=["standing", "seated"], default="standing")
    b.add_argument("--fps", type=float, default=30.0)
    b.add_argument("--bpm", type=float); b.add_argument("--offset", type=float, default=0.0)
    b.add_argument("--music-title", default="")
    b.add_argument("--chair", default="", help="seated only: chair | wheelchair | stool ...")
    b.add_argument("--viewer", action="store_true")
    b.add_argument("--source-type", choices=["own_recording", "public_dataset", "screen_capture", "video_link", "user_upload"])
    b.add_argument("--rights", default="", help="licence / owner, e.g. 'self-filmed, P01 consent form 2026-12-10'")
    b.add_argument("--consent", choices=["yes", "no", "unknown"], default="unknown")
    b.add_argument("--allowed-use", choices=["research", "training", "product"], default="research")

    s = sub.add_parser("summary"); s.add_argument("path")
    a = ap.parse_args()

    if a.cmd == "build":
        if a.web:
            m = load_web_clip(a.web)
            if a.posture != "standing":
                m.posture = a.posture
        else:
            m = (load_mediapipe_npz(a.mediapipe, a.posture) if a.mediapipe else load_aist_keypoints3d(a.aist, posture=a.posture))
        if a.bpm:
            m.music.update(bpm=a.bpm, offset_s=a.offset)
        if a.music_title:
            m.music["title"] = a.music_title
        if a.posture == "seated" and a.chair:
            m.chair = {"type": a.chair}
        if not (a.web and m.provenance):              # a web clip carries its own provenance
            m.provenance = {"source_type": a.source_type or ("public_dataset" if a.aist else "own_recording"),
                            "rights": a.rights or ("AIST++ / AIST Dance DB terms" if a.aist else ""),
                            "consent": {"yes": True, "no": False}.get(a.consent), "allowed_use": a.allowed_use}
        m = postprocess(m, fps=a.fps)
        save_motion(m, a.out)
        if a.viewer:
            to_viewer_json(m, a.out + ".viewer.json")
        print(json.dumps(summary(m), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(summary(load_motion(a.path)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
