"""Validate research records without changing labels, videos or models.

  python validate_foundation.py
  python validate_foundation.py --folder PATH --report NEW_REPORT.json

This checks record consistency. It does not review a person's identity, action,
tracking correctness or actual video quality. CSV files are authoritative;
foundation_reference.xlsx is only the initial reference snapshot.
"""
import argparse
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import re


def read_csv(root, filename):
    with (root / filename).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        rows = [dict(row) for row in reader if any(str(v or "").strip() for v in row.values())]
    return headers, rows


def read_json(root, filename):
    return json.loads((root / filename).read_text(encoding="utf-8-sig"))


def integer(value):
    if not re.fullmatch(r"0|[1-9][0-9]*", str(value)):
        raise ValueError(f"0 이상의 정수 프레임 번호가 필요합니다: {value!r}")
    return int(value)


def real_date(value):
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def validate(root):
    root = Path(root)
    errors = []
    try:
        schema = read_json(root, "schema.json")
        sources = read_json(root, "source_manifest.json")
        _, label_rows = read_csv(root, "label_definitions.csv")
        _, video_rows = read_csv(root, "video_registry.csv")
        segment_headers, segments = read_csv(root, "segments_review.csv")
        issue_headers, issues = read_csv(root, "tracking_issues.csv")
        _, predictions = read_csv(root, "segment_predictions_review.csv")
        _, comparisons = read_csv(root, "model_comparison.csv")
        evaluation_headers, evaluations = read_csv(root, "model_evaluation_template.csv")
        _, class_metrics = read_csv(root, "class_metrics.csv")
    except (OSError, ValueError, KeyError) as error:
        return {"record_checks_passed": False, "errors": [str(error)], "human_video_review_performed": False}

    def check(condition, message):
        if not condition:
            errors.append(message)

    check(schema["legacy_vocabulary"] == {"Arm Lower": 0, "Arm Raise": 1, "Side Lean": 2, "Side Reach": 3}, "기존 모델 라벨 번호가 바뀌었습니다.")
    check(segment_headers == schema["segment_columns"], "구간 기록 열이 schema.json과 다릅니다.")
    check(issue_headers == schema["issue_columns"], "추적 오류 기록 열이 schema.json과 다릅니다.")
    check(evaluation_headers == schema["evaluation_columns"], "새 평가 기록 열이 schema.json과 다릅니다.")
    if errors:
        return {"record_checks_passed": False, "errors": errors, "human_video_review_performed_by_validator": False}
    labels = {r["label_name"]: r for r in label_rows}
    videos = {r["video_id"]: r for r in video_rows}
    check(len(labels) == len(label_rows), "라벨 이름이 중복됩니다.")
    check(len({r["class_key"] for r in label_rows}) == len(label_rows), "class_key가 중복됩니다.")
    check(len(videos) == len(video_rows), "video_id가 중복됩니다.")
    check({r["label_name"] for r in label_rows if r["status"] == "current"} == set(schema["active_labels"]), "활성 라벨 목록이 맞지 않습니다.")
    check({r["label_name"] for r in label_rows if r["status"] == "planned"} == set(schema["planned_labels"]), "기말 후보 라벨 목록이 맞지 않습니다.")
    for label, model_id in schema["legacy_vocabulary"].items():
        check(label in labels and labels[label]["legacy_model_id"] == str(model_id), f"기존 모델 번호 불일치: {label}")
    for row in label_rows:
        if row["status"] == "planned":
            check(row["legacy_model_id"] == "", f"기말 후보에 기존 모델 번호를 임의 부여했습니다: {row['label_name']}")
    for video in video_rows:
        parent = video["derived_from_video_id"]
        if parent:
            check(parent in videos, f"부모 영상이 없습니다: {parent}")
            if parent in videos:
                check(video["recording_group_id"] == videos[parent]["recording_group_id"], f"파생 영상의 원본 그룹이 다릅니다: {video['video_id']}")
                if video["person_id"] and videos[parent]["person_id"]:
                    check(video["person_id"] == videos[parent]["person_id"], "파생본의 수행자 ID가 원본과 다릅니다.")
    segment_ids = set()
    approved = 0
    main_count = 0
    for row in segments:
        sid = row["segment_id"]
        check(bool(sid) and sid not in segment_ids, f"비어 있거나 중복된 segment_id: {sid}")
        segment_ids.add(sid)
        check(row["video_id"] in videos, f"알 수 없는 video_id: {sid}")
        try:
            start, stop = integer(row["start_frame"]), integer(row["stop_frame_exclusive"])
            check(stop > start, f"종료 프레임이 시작보다 크지 않습니다: {sid}")
            if row["video_id"] in videos:
                video = videos[row["video_id"]]
                check(stop <= integer(video["frame_count"]), f"영상 범위를 벗어난 구간: {sid}")
                check(row["recording_group_id"] == video["recording_group_id"], f"원본 녹화 그룹 불일치: {sid}")
        except ValueError as error:
            errors.append(f"{sid}: {error}")
        for field, allowed in schema["enums"].items():
            check(row[field] in allowed, f"허용되지 않은 {field}: {sid} / {row[field]}")
        check(not row["reviewed_label"] or row["reviewed_label"] in schema["active_labels"], f"활성화하지 않은 라벨: {sid}")
        if row["review_status"] == "approved":
            approved += 1
            for field in schema["main_evaluation_requirements"]["required_human_fields"]:
                check(bool(row[field].strip()), f"승인 구간의 필수 기록 누락: {sid} / {field}")
            check(real_date(row["reviewed_at"]), f"검토 날짜 형식 오류: {sid}")
            check(row["tracking_status"] not in {"not_reviewed", "suspected_id_switch", "confirmed_id_switch", "missing_pose"}, f"추적 문제가 해결되지 않은 승인 구간: {sid}")
        if row["evaluation_use"] == "main":
            main_count += 1
            for field, expected in schema["main_evaluation_requirements"].items():
                if field != "required_human_fields":
                    check(row[field] == expected, f"주 평가 조건 불충족: {sid} / {field}")
    by_segment = {r["segment_id"]: r for r in segments}
    main_rows = [r for r in segments if r["evaluation_use"] == "main" and r["review_status"] == "approved"]
    for i, left in enumerate(main_rows):
        for right in main_rows[i+1:]:
            if left["video_id"] == right["video_id"]:
                try:
                    overlap = max(integer(left["start_frame"]), integer(right["start_frame"])) < min(integer(left["stop_frame_exclusive"]), integer(right["stop_frame_exclusive"]))
                    check(not overlap, f"주 평가 구간의 프레임이 중복됩니다: {left['segment_id']} / {right['segment_id']}")
                except ValueError:
                    pass  # The invalid frame fields were already reported above.
    for issue in issues:
        check(issue["video_id"] in videos, f"오류 기록의 영상이 없습니다: {issue['issue_id']}")
        check(not issue["segment_id"] or issue["segment_id"] in by_segment, f"오류 기록의 구간이 없습니다: {issue['issue_id']}")
        check(issue["evidence_status"] in {"suspected", "confirmed"}, "오류 확인 수준은 suspected/confirmed여야 합니다.")
        check(issue["severity"] in {"info", "warning", "critical"}, "허용되지 않은 오류 심각도입니다.")
        check(issue["decision"] in {"pending", "monitor", "mask", "split", "exclude", "reextract"}, "허용되지 않은 오류 처리 결정입니다.")
        try:
            start, stop = integer(issue["start_frame"]), integer(issue["stop_frame_exclusive"])
            check(stop > start, "추적 오류 프레임 범위가 잘못됐습니다.")
            if issue["video_id"] in videos:
                check(stop <= integer(videos[issue["video_id"]]["frame_count"]), "추적 오류 범위가 영상을 벗어납니다.")
        except ValueError as error:
            errors.append(str(error))
        if issue["evidence_status"] == "confirmed":
            check(bool(issue["evidence_reference"] and issue["reviewer"] and real_date(issue["reviewed_at"])), "확정한 오류에는 영상 근거·검토자·검토일이 필요합니다.")

    run_ids = {r["run_id"] for r in comparisons}
    check(len(run_ids) == len(comparisons), "평가 run_id가 중복됩니다.")
    keys = set()
    for p in predictions:
        key = (p["run_id"], p["segment_id"])
        check(key not in keys, f"중복 예측 기록: {key}")
        keys.add(key)
        check(p["run_id"] in run_ids, f"등록하지 않은 실행: {p['run_id']}")
        if p["segment_id"] in by_segment:
            check(p["legacy_reference_label"] == by_segment[p["segment_id"]]["legacy_label"], "기존 라벨 참조가 바뀌었습니다.")
        else:
            # New segments can be added before predictions exist; a prediction
            # referencing a missing original segment is still an error.
            check(False, f"예측의 구간 참조가 없습니다: {p['segment_id']}")
        check(p["predicted_label"] in schema["legacy_vocabulary"], "과거 모델에 없는 예측 라벨입니다.")
        check(p["correct_legacy"] == str(int(p["legacy_reference_label"] == p["predicted_label"])), "정답 일치 여부가 라벨과 다릅니다.")
        check(p["error_category"] in {"unreviewed", "label_ambiguity", "tracking", "occlusion", "motion_confusion", "other"}, "허용되지 않은 오류 원인 분류입니다.")
        check(p["cause_status"] in {"unreviewed", "hypothesis", "confirmed"}, "허용되지 않은 원인 확인 수준입니다.")
    for comparison in comparisons:
        matching = [p for p in predictions if p["run_id"] == comparison["run_id"]]
        for role, prefix in (("train", "train"), ("validation", "validation")):
            chosen = [p for p in matching if p["split"] == role]
            check(len(chosen) == int(comparison[prefix + "_samples"]), "평가 분모가 예측 행 수와 다릅니다.")
            check(sum(int(p["correct_legacy"]) for p in chosen) == int(comparison[prefix + "_correct"]), "정답 수가 예측 기록과 다릅니다.")
        check(comparison["independent_test"] == "false" and comparison["label_review_status"] == "pending_v1", "기존 참고 평가를 새 독립 테스트로 표시하면 안 됩니다.")
        check(abs(float(comparison["validation_accuracy"]) - int(comparison["validation_correct"]) / int(comparison["validation_samples"])) < 1e-10, "정확도 계산 불일치입니다.")
        per_class = [r for r in class_metrics if r["run_id"] == comparison["run_id"]]
        check(len(per_class) == len(schema["legacy_vocabulary"]), "클래스별 평가 행이 빠졌습니다.")
        check(sum(int(r["support"]) for r in per_class) == int(comparison["validation_samples"]), "클래스별 표본 수 합계가 맞지 않습니다.")
        if per_class:
            check(abs(sum(float(r["f1"]) for r in per_class) / len(per_class) - float(comparison["validation_macro_f1"])) < 1e-10, "Macro-F1 평균 불일치입니다.")
    for evaluation in evaluations:
        for field in ("evaluation_id", "run_id", "model", "checkpoint_reference", "dataset_version", "vocabulary_version", "split_manifest_reference", "evaluation_protocol"):
            check(bool(evaluation[field]), f"새 평가의 필수 항목 누락: {field}")
        if evaluation["samples"] or evaluation["correct"]:
            try:
                n, correct = integer(evaluation["samples"]), integer(evaluation["correct"])
                check(n > 0 and correct <= n, "새 평가의 표본·정답 수가 잘못됐습니다.")
                check(bool(evaluation["accuracy"]) and abs(float(evaluation["accuracy"]) - correct/n) < 1e-10, "새 평가 정확도는 정답/표본이어야 합니다.")
            except (ValueError, ZeroDivisionError) as error:
                errors.append(str(error))
    project = Path(sources["project_root"])
    original = project / sources["legacy_annotations"]
    if original.is_file():
        check(hashlib.sha256(original.read_bytes()).hexdigest() == sources["legacy_annotations_sha256"], "기존 reviewed_segments.csv가 변경됐습니다.")
    approved_labels = {r["reviewed_label"] for r in main_rows}
    return dict(record_checks_passed=not errors, errors=errors, segment_rows=len(segments),
                pending_v1_segments=sum(r["review_status"] in {"pending_v1", "in_review"} for r in segments),
                approved_segments=approved, main_evaluation_segments=main_count,
                recorded_tracking_issues=len(issues), new_evaluation_records=len(evaluations),
                human_video_review_performed_by_validator=False,
                reviewed_main_segments_available=not errors and main_count > 0,
                all_active_labels_have_approved_main_data=not errors and set(schema["active_labels"]).issubset(approved_labels),
                independent_test_readiness="not_assessed_requires_new_group_split",
                note="기록의 구조 검사입니다. 사람의 동작·동일 인물 추적·관절 품질을 확인한 결과가 아닙니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = validate(args.folder)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    return 0 if result["record_checks_passed"] else 1


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())
