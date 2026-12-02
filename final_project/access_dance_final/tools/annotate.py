"""Local ACCESS DANCE annotation server. Reads the legacy project and saves only this dataset."""

import argparse
from collections import Counter
import csv
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import numpy as np

from joint_geometry import SIDES, from_labeler, json_numeric, measured, rows_for_export
from playback import browser_video


HERE = Path(__file__).resolve().parents[1]
MANUAL_JOINT_OPTIONS = {
    "hand_height": ("", "low", "chest", "shoulder", "high"),
    "elbow_configuration": ("", "bent", "semi_bent", "extended"),
    "elbow_position": ("", "close", "open"),
    "elbow_dynamics": ("", "flexing", "extending", "holding"),
    "palm_direction": ("", "up", "down", "inward", "outward", "unknown"),
    "finger_state": ("", "open", "closed", "point", "other", "unknown"),
    "wrist_form": ("", "neutral", "flexed", "extended", "unknown"),
    "joint_review": ("", "review", "confirmed"),
}
JOINT_FIELDS = {f"{side}_{key}": choices for side in SIDES for key, choices in MANUAL_JOINT_OPTIONS.items()}
FIELDS = (
    "annotation_id", "video_id", "start_frame", "end_frame", "start_time", "end_time",
    "duration_s", "primary_action_id", "secondary_action_ids", "body_side", "direction",
    "amplitude", "speed", "confidence", "occlusion", "annotation_status", "tracking_quality",
    "notes", "provenance", "motion_repetition", *JOINT_FIELDS,
)
OPTIONS = {
    "body_side": ("", "left", "right", "both"),
    "direction": ("", "up", "down", "left", "right", "forward", "backward", "side", "diagonal", "circular"),
    "amplitude": ("", "small", "medium", "large"),
    "speed": ("", "slow", "normal", "fast"),
    "confidence": ("", "low", "medium", "high"),
    "occlusion": ("", "none", "partial", "severe"),
    "annotation_status": ("draft", "review", "confirmed", "legacy_reviewed"),
    "tracking_quality": ("unchecked", "usable", "low_visibility", "missing", "person_mismatch"),
    "motion_repetition": ("", "single", "repeated"),
    **JOINT_FIELDS,
}
CONFIRMED = {"confirmed", "legacy_reviewed"}
STATE_IDS = {"10", "11"}
TARGET_VIDEOS = 5


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8-sig", newline="", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class Conflict(ValueError):
    pass


class Dataset:
    def __init__(self, project, annotation_file, registry_path, video_root=None):
        self.project = project.resolve()
        self.video_root = video_root.resolve() if video_root else self.project
        self.path = annotation_file
        self.labels = read_csv(HERE / "annotations/label_definitions.csv")
        self.label_ids = {r["action_id"] for r in self.labels}
        if [r["action_id"] for r in self.labels] != [f"{i:02d}" for i in range(30)]:
            raise ValueError("Action IDs must be ordered 00–29.")
        rules = read_csv(HERE / "annotations/label_joint_rules.csv")
        if [r["action_id"] for r in rules] != [r["action_id"] for r in self.labels]:
            raise ValueError("Joint review rule IDs must match the action definitions.")
        for label, rule in zip(self.labels, rules):
            label["joint_review_rule"] = rule["joint_review_rule"]
        self.videos = {}
        for row in read_csv(registry_path):
            vid = row["video_id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", vid) or vid in self.videos:
                raise ValueError(f"Duplicate or invalid video ID: {vid}")
            for field in ("width", "height", "total_frames"):
                row[field] = int(row[field])
            row["fps"] = float(row["fps"])
            if not math.isfinite(row["fps"]) or min(row["width"], row["height"], row["fps"], row["total_frames"]) <= 0:
                raise ValueError(f"Invalid frame metadata: {vid}")
            self.videos[vid] = row
        self.guard = Lock()
        self.video_guard = Lock()
        self.pose_cache = {}
        self.joint_guard = Lock()
        self.joint_cache = {}

    def project_asset(self, name, video=False):
        root = self.video_root if video else self.project
        p = (root / name).resolve()
        if not p.is_relative_to(root):
            raise ValueError("Asset paths must stay inside the configured root.")
        return p

    def bootstrap(self):
        with self.guard:
            if self.path.exists():
                return
            definitions = read_csv(self.project / "research_foundation/motion_labels_v2/label_definitions.csv")
            existing = [(r["study_id"], r["label_name"]) for r in definitions]
            if existing != [(r["action_id"], r["action_name"]) for r in self.labels[:12]]:
                raise ValueError("Legacy action IDs or names differ from the new definitions.")
            source = self.project / "research_foundation/motion_labels_v3/segments.csv"
            rows = []
            for item in read_csv(source):
                reviewed = item["evaluation_status"] == "evaluate"
                low = float(item["reextracted_wrist_visibility_fraction"] or "0") < 0.5
                rows.append(self.validate({
                    "annotation_id": item["segment_id"], "video_id": item["video_id"],
                    "start_frame": int(item["start_frame"]), "end_frame": int(item["stop_frame_exclusive"]),
                    "primary_action_id": item["study_id"],
                    "annotation_status": "legacy_reviewed" if reviewed else "review",
                    "tracking_quality": "low_visibility" if low else "unchecked",
                    "notes": item["video_evidence"], "provenance": "motion_labels_v3/segments.csv",
                }))
            write_csv(self.path, rows, FIELDS)

    def validate(self, item):
        video = self.videos.get(item.get("video_id"))
        if video is None:
            raise ValueError("등록된 영상을 선택하세요.")
        start, end = item.get("start_frame"), item.get("end_frame")
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= video["total_frames"]:
            raise ValueError("시작 < 종료여야 하며 프레임은 영상 범위 안이어야 합니다.")
        primary = item.get("primary_action_id")
        secondary = item.get("secondary_action_ids", "")
        if type(secondary) is not str or not isinstance(primary, str) or primary not in self.label_ids:
            raise ValueError("유효한 행동 라벨을 선택하세요.")
        secondary_ids = [value.strip() for value in secondary.split("|") if value.strip()]
        if set(secondary_ids) - self.label_ids or len(set(secondary_ids)) != len(secondary_ids) or primary in secondary_ids:
            raise ValueError("보조 라벨은 주 라벨과 다르고 중복되지 않아야 합니다.")
        if (primary in STATE_IDS and secondary_ids) or set(secondary_ids) & STATE_IDS:
            raise ValueError("Neutral과 Transition은 다른 행동과 함께 기록할 수 없습니다.")
        fps = video["fps"]
        row = {k: str(item.get(k, "")) for k in FIELDS}
        row.update(start_frame=str(start), end_frame=str(end), start_time=f"{start/fps:.6f}",
                   end_time=f"{end/fps:.6f}", duration_s=f"{(end-start)/fps:.6f}",
                   secondary_action_ids="|".join(secondary_ids))
        row["annotation_status"] = row["annotation_status"] or "draft"
        row["tracking_quality"] = row["tracking_quality"] or "unchecked"
        for k, choices in OPTIONS.items():
            if row[k] not in choices:
                raise ValueError(f"유효한 {k} 값을 선택하세요.")
        if len(row["notes"]) > 4000:
            raise ValueError("메모는 4,000자 이하여야 합니다.")
        return row

    def revision(self):
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def coverage(self, rows):
        confirmed = Counter(r["primary_action_id"] for r in rows if r["annotation_status"] in CONFIRMED)
        review = Counter(r["primary_action_id"] for r in rows if r["annotation_status"] == "review")
        videos = {key: set() for key in self.label_ids}
        tests = {key: set() for key in self.label_ids}
        for r in rows:
            if r["annotation_status"] not in CONFIRMED:
                continue
            action, v = r["primary_action_id"], self.videos[r["video_id"]]
            group = v["recording_session"] or v["video_id"]
            videos[action].add(group)
            if v["dataset_split"] in {"test_a", "test_b", "test"}:
                tests[action].add(group)
        return [
            dict(action_id=key, action_name=label["action_name"], confirmed_segments=confirmed[key],
                 review_segments=review[key], independent_recordings=len(videos[key]),
                 held_out_recordings=len(tests[key]), recordings_needed=max(0, TARGET_VIDEOS-len(videos[key])))
            for label in self.labels for key in (label["action_id"],)
        ]

    def state(self):
        data = self.path.read_bytes()
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
        return dict(annotations=rows, revision=hashlib.sha256(data).hexdigest(), coverage=self.coverage(rows))

    def save(self, payload, remove=False):
        with self.guard:
            if payload.get("revision") != self.revision():
                raise Conflict("다른 탭에서 파일이 갱신되었습니다. 다시 불러온 뒤 저장하세요.")
            rows = read_csv(self.path)
            item = payload.get("annotation")
            if not isinstance(item, dict):
                raise ValueError("구간 데이터가 없습니다.")
            key = item.get("annotation_id")
            previous = next((r for r in rows if r["annotation_id"] == key), None)
            if key and previous is None:
                raise ValueError("기존 구간을 찾을 수 없습니다.")
            if remove:
                if not previous:
                    raise ValueError("삭제할 구간을 선택하세요.")
                rows.remove(previous)
            else:
                row = self.validate(item)
                if row["annotation_status"] == "legacy_reviewed" and (not previous or previous["annotation_status"] != "legacy_reviewed"):
                    raise ValueError("기존 검토 기록 상태는 가져온 구간에서만 사용할 수 있습니다.")
                row["annotation_id"] = key or f"final_{uuid4().hex[:16]}"
                row["provenance"] = previous["provenance"] if previous else "manual_final"
                if previous:
                    rows[rows.index(previous)] = row
                else:
                    rows.append(row)
            rows.sort(key=lambda r: (r["video_id"], int(r["start_frame"]), int(r["end_frame"]), r["annotation_id"]))
            write_csv(self.path, rows, FIELDS)
            return self.state()

    def poses(self, video_id):
        v = self.videos[video_id]
        with self.guard:
            if video_id in self.pose_cache:
                return self.pose_cache[video_id]
            data = np.full((v["total_frames"], 2, 33, 4), np.nan, dtype="<f4")
            if v["comparison_path"]:
                with np.load(self.project_asset(v["comparison_path"]), allow_pickle=False) as blob:
                    idx = blob["frame"]
                    data[idx, 1, :, :3] = blob["A"]
                    data[idx, 1, :, 3] = blob["visibility"]
            if v["pose_path"]:
                with np.load(self.project_asset(v["pose_path"]), allow_pickle=False) as blob:
                    idx = blob["frames"]
                    data[idx, 0] = blob["plane"]
                    data[idx, 0, :, 0] /= v["width"]
                    data[idx, 0, :, 1] /= -v["height"]
                    data[idx, 1] = blob["world"]
            self.pose_cache[video_id] = data.tobytes()
            return self.pose_cache[video_id]

    def playback(self, video_id):
        v = self.videos[video_id]
        with self.video_guard:
            return browser_video(self.project_asset(v["local_path"], video=True), v)

    def joint_features(self, video_id):
        v = self.videos[video_id]
        with self.joint_guard:
            if video_id in self.joint_cache:
                return self.joint_cache[video_id]
            pose = np.frombuffer(self.poses(video_id), dtype="<f4").reshape(-1, 2, 33, 4)
            features = from_labeler(pose, v["width"], v["height"], v["fps"])
            if v["comparison_path"]:
                with np.load(self.project_asset(v["comparison_path"]), allow_pickle=False) as blob:
                    idx, visibility = blob["frame"], blob["visibility"]
                    for side, joints in SIDES.items():
                        for name, key in (("course_raw_xyz_m", "A"), ("course_smoothed_xyz_m", "C")):
                            coordinates = np.full((len(pose), 3, 3), np.nan)
                            xyz = blob[key][:, joints]
                            coordinates[idx] = measured(xyz, (visibility[:, joints] >= .5) & np.isfinite(xyz).all(axis=-1))
                            features[side][name] = coordinates
            self.joint_cache[video_id] = features
            return features


class App(BaseHTTPRequestHandler):
    STATIC = {"/": "index.html", "/app.js": "app.js", "/joints.js": "joints.js", "/style.css": "style.css"}

    def content(self, data, kind, status=HTTPStatus.OK, download=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def json(self, value, status=HTTPStatus.OK, download=None):
        self.content(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                     "application/json; charset=utf-8", status, download)

    def stream_video(self, asset):
        size = asset.stat().st_size
        start, end = 0, size - 1
        request = self.headers.get("Range")
        if request:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", request)
            if match and any(match.groups()):
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(end, int(last)) if last else end
                else:
                    start = max(0, size - int(last))
            if not match or not any(match.groups()) or not start <= end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        with asset.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT if request else HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(asset.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(remaining))
            if request:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            while remaining:
                block = stream.read(min(remaining, 256*1024))
                if not block:
                    return
                self.wfile.write(block)
                remaining -= len(block)

    def do_GET(self):
        try:
            self.get()
        except ConnectionError:
            pass
        except FileNotFoundError:
            self.json({"error": "등록된 파일을 찾을 수 없습니다."}, HTTPStatus.NOT_FOUND)
        except ValueError as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    do_HEAD = do_GET

    def get(self):
        request = urlsplit(self.path)
        path = request.path
        data = self.server.dataset
        if path in self.STATIC:
            file = HERE / "visualization" / self.STATIC[path]
            self.content(file.read_bytes(), f"{mimetypes.guess_type(file.name)[0]}; charset=utf-8")
        elif path == "/favicon.ico":
            self.content(b"", "image/x-icon", HTTPStatus.NO_CONTENT)
        elif path == "/api/project":
            self.json(dict(labels=data.labels, videos=list(data.videos.values()), target_videos=TARGET_VIDEOS,
                           options=OPTIONS, **data.state()))
        elif path in {"/video", "/api/pose", "/api/joints", "/export/joint_features.csv"}:
            vid = parse_qs(request.query).get("video", [""])[0]
            if vid not in data.videos:
                raise ValueError("등록되지 않은 영상입니다.")
            if path == "/video":
                self.stream_video(data.playback(vid))
            elif path == "/api/pose":
                self.content(data.poses(vid), "application/octet-stream")
            elif path == "/api/joints":
                features = data.joint_features(vid)
                self.json({side: {name: json_numeric(value) for name, value in values.items()
                                  if name not in {"bend_normal_body", "elbow_cosine", "chain_length_m",
                                                  "image_visibility", "projected_reach_sw", "projected_chain_sw"}}
                           for side, values in features.items()})
            else:
                video = data.videos[vid]
                times = np.arange(video["total_frames"]) / video["fps"]
                rows = rows_for_export(data.joint_features(vid), times)
                first = next(rows)
                stream = io.StringIO(newline="")
                writer = csv.DictWriter(stream, fieldnames=tuple(first))
                writer.writeheader()
                writer.writerow(first)
                writer.writerows(rows)
                self.content(stream.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8", download=f"{vid}_joint_features.csv")
        elif path == "/export/annotations.csv":
            self.content(data.path.read_bytes(), "text/csv; charset=utf-8", download="annotations.csv")
        elif path == "/export/annotations.json":
            self.json(data.state()["annotations"], download="annotations.json")
        else:
            self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path not in {"/api/save", "/api/delete"}:
            self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        local_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
        if self.headers.get("Origin") not in local_origins or self.headers.get_content_type() != "application/json":
            self.json({"error": "로컬 라벨링 화면의 요청만 허용합니다."}, HTTPStatus.FORBIDDEN)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 64*1024:
                raise ValueError("요청 크기가 유효하지 않습니다.")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("구간 데이터가 없습니다.")
            self.json(self.server.dataset.save(body, remove=self.path == "/api/delete"))
        except Conflict as error:
            self.json({"error": str(error)}, HTTPStatus.CONFLICT)
        except ValueError as error:
            self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parent)
    parser.add_argument("--video-root", type=Path, help="Read registered video paths under this local folder.")
    parser.add_argument("--registry", type=Path, default=HERE / "dataset/videos.csv")
    parser.add_argument("--annotations", type=Path, default=HERE / "annotations/annotations.csv")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--initialize", action="store_true", help="Import the legacy annotations once and exit.")
    args = parser.parse_args()
    dataset = Dataset(args.project, args.annotations, args.registry, args.video_root)
    dataset.bootstrap()
    if args.initialize:
        n = len(dataset.state()["annotations"])
        print(f"{n} annotations: {args.annotations}")
        return
    for vid, video in dataset.videos.items():
        if video.get("playback_conversion") == "webm":
            try:
                dataset.playback(vid)
            except (FileNotFoundError, ValueError) as error:
                print(f"Playback unavailable for {vid}: {error}", flush=True)
    with ThreadingHTTPServer(("127.0.0.1", args.port), App) as server:
        server.dataset = dataset
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
