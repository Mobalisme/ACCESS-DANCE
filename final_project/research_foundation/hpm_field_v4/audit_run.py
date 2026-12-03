"""Audit a completed V4 run without modifying its original artifacts."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics

import cv2
import numpy as np

from prepare import JOINTS, cache_clip, CACHE


EXPECTED = {"ballet_0911": 160, "ballet_1607": 158, "chelsie_0256_take2": 356}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0}
    q25, median, q75, p90 = np.percentile(values, [25, 50, 75, 90])
    return {"count": len(values), "mean": float(values.mean()), "median": float(median),
            "p25": float(q25), "p75": float(q75), "p90": float(p90)}


def joint_summary(audit, rtm, mp, final):
    state = Counter(row["status"] for row in audit)
    kept = np.isfinite(final).all(axis=-1)
    return {
        "status": dict(state),
        "choices_among_accepted": dict(Counter(row["choice"] for row, keep in zip(audit, kept) if keep)),
        "occlusion_labels": dict(Counter(row["occlusion"] for row in audit)),
        "rtm_score": distribution([row["rt_score"] for row in audit]),
        "mp_visibility": distribution([row["mp_visibility"] for row in audit]),
        "teacher_distance_crop_px": distribution(np.linalg.norm(rtm-mp, axis=-1)),
        "teacher_distance_shoulder_spans": distribution([row["teacher_gap_spans"] for row in audit]),
        "accepted_shift_from_rtm_crop_px": distribution(np.linalg.norm(final-rtm, axis=-1)),
        "accepted_shift_from_mp_crop_px": distribution(np.linalg.norm(final-mp, axis=-1)),
        "limb_direction_disagreement_deg": distribution([row["direction_disagreement_deg"] for row in audit]),
    }


def pose_audit(clip, folder, baseline=None):
    frames_expected = EXPECTED[clip]
    _, affine, (rtm, _, source_rtm), (mp, _, source_mp), saved_ids, pts = cache_clip(CACHE / f"{clip}.npz")
    with np.load(folder / f"{clip}.npz", allow_pickle=False) as data:
        final = data["xy"]
        if final.shape != (frames_expected, len(JOINTS), 2) or data["rgb"].shape != (frames_expected,128,128,3):
            raise ValueError(f"{clip}: unexpected coordinate or RGB dimensions")
        for key, expected in (("frame", saved_ids), ("seconds", pts), ("source_from_input", affine)):
            if not np.array_equal(data[key], expected):
                raise ValueError(f"{clip}: {key} differs from frozen input")
    rows = csv_rows(folder / f"{clip}_joints.csv")
    table = {(int(row["frame"]), row["joint"]):row for row in rows}
    expected_keys = [(int(frame),joint) for frame in saved_ids for joint in JOINTS]
    if len(rows) != len(expected_keys) or set(table) != set(expected_keys):
        raise ValueError(f"{clip}: CSV membership differs from NPZ")
    audit = [table[key] for key in expected_keys]
    kept = np.isfinite(final).all(axis=-1)
    from_csv = np.array([[float(row[key]) if row[key] else np.nan
                          for key in ("pseudo_x_crop","pseudo_y_crop")] for row in audit]).reshape(final.shape)
    if not np.allclose(final, from_csv, equal_nan=True, atol=1e-4):
        raise ValueError(f"{clip}: CSV pseudo coordinates differ from NPZ")
    if not np.array_equal(kept.ravel(), [row["status"]=="auto_pseudo" for row in audit]):
        raise ValueError(f"{clip}: CSV statuses differ from accepted NPZ coordinates")
    hpm = np.array([[float(row[key]) if row[key] else np.nan
                     for key in ("hpm_x_crop","hpm_y_crop")] for row in audit]).reshape(final.shape)
    confusion = {}
    for a,b in ((0,1),(2,3),(4,5),(6,7)):
        direct=np.linalg.norm(rtm[:,[a,b]]-mp[:,[a,b]],axis=-1).sum(axis=1)
        swapped=np.linalg.norm(rtm[:,[a,b]]-mp[:,[b,a]],axis=-1).sum(axis=1)
        finite=np.isfinite(direct)&np.isfinite(swapped)
        confusion[JOINTS[a].removeprefix("left_")] = {
            "comparable_frames":int(finite.sum()),
            "swapping_one_teacher_pair_reduces_gap_by_over_4_crop_px":int(((direct-swapped>4)&finite).sum()),
        }
    counts=Counter(row["status"] for row in audit)
    report = {
        "frames": frames_expected, "slots": len(audit), "accepted": int(kept.sum()),
        "frames_with_four_or_more_accepted_joints": int((kept.sum(axis=1)>=4).sum()),
        "status":dict(counts), "pts_interval_seconds":distribution(np.diff(pts)),
        "teacher_distance_recording_px":distribution(np.linalg.norm(source_rtm-source_mp,axis=-1)),
        "per_joint":{name:joint_summary(audit[j::len(JOINTS)],rtm[:,j],mp[:,j],final[:,j])
                     for j,name in enumerate(JOINTS)},
        "left_right_disagreement_proxy":confusion,
        "hpm_to_rtmpose_crop_px":distribution(np.linalg.norm(hpm-rtm,axis=-1)),
        "hpm_to_mediapipe_crop_px":distribution(np.linalg.norm(hpm-mp,axis=-1)),
    }
    if baseline is not None:
        with np.load(baseline / f"{clip}.npz", allow_pickle=False) as data:
            previous = data["xy"]
        common = kept & np.isfinite(previous).all(axis=-1)
        report["change_from_frozen_teachers_pass"]={
            "changed_on_common_accepted":int((np.linalg.norm(final[common]-previous[common],axis=-1)>1e-4).sum()),
            "gained_slots":int((kept & ~np.isfinite(previous).all(axis=-1)).sum()),
            "lost_slots":int((~kept & np.isfinite(previous).all(axis=-1)).sum()),
            "shift_crop_px":distribution(np.linalg.norm(final[common]-previous[common],axis=-1)),
        }
    return report


def trial_audit(run, protocol):
    selected = load_json(run / "selected.json")
    records = [json.loads(line) for line in (run/"trials.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
    trained = {row["trial"]:row for row in records if "decode_metrics" in row}
    reused = {row["trial"]:row["reused"] for row in records if "reused" in row}
    issues = []
    if len(trained)+len(reused)!=len(records):
        issues.append("Unexpected or duplicate trial rows")
    work = set()
    groups = {}
    dev = {tuple(key) for key in protocol["dev_frames"]}
    audit_rows=[]
    for key,row in trained.items():
        ckpt=run/(key+".pt")
        if not ckpt.is_file() or ckpt.stat().st_size<=0:
            issues.append(f"Missing/empty checkpoint: {ckpt.name}")
        else:
            work.add(ckpt.name)
        names=Counter()
        for group,frame in row["train_frames"]:
            if (group,frame) in dev:
                issues.append(f"Train/dev collision: {key} {group} {frame}")
            source=group if group in EXPECTED else "original"
            names[source]+=1
        metric = row["decode_metrics"][str(row["selected_k"])]
        audit_rows.append({
            "trial":key, "hypothesis":row.get("hypothesis"), "selected_k":row["selected_k"],
            "crop_px":metric["mean"], "per_joint_crop_px":dict(zip(JOINTS,metric["joint"])),
            "oracle_top16_crop_px":metric["oracle_top16"], "retain":row["retained"],
            "train_rows_by_recording":dict(names), "strength":row["strength"],"lr":row["lr"],
            "optimizer_steps":len(row["loss"]), "seconds":row.get("seconds"),
        })
    for key,tag in selected.items():
        try:
            budget, seed, condition = key.split("_")
            trial = trained[tag]
            lookup=f"{budget}_{condition}_seed{seed}"
            if not trial["retained"] or not (tag.startswith(lookup+"_") or reused.get(lookup)==tag):
                raise ValueError
            metrics=trial["decode_metrics"][str(trial["selected_k"])]
            key_name=f"{budget}_{condition}"
            groups.setdefault(key_name,{})[seed]=metrics["mean"]
        except (KeyError,ValueError):
            issues.append(f"Invalid final trial selection: {key}={tag}")
    for budget in protocol["budgets"]:
        for condition in "ABCD":
            if len(groups.get(f"{budget}_{condition}",{}))!=len(protocol["seeds"]):
                issues.append(f"Missing final selections for {budget}/{condition}")
    return {"trained_count":len(trained), "checkpoint_count":len(work), "reused":reused,
            "undocumented_checkpoints":sorted(p.name for p in run.glob("*.pt") if p.name not in work),
            "selected":selected,"issues":issues,"trials":audit_rows,
            "selected_means":{key:{"by_seed":scores,"mean":statistics.mean(scores.values())}
                              for key,scores in sorted(groups.items())}}


def video_audit(path, latest_sample):
    cap=cv2.VideoCapture(str(path))
    try:
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        count=0
        while True:
            decoded, frame = cap.read()
            if not decoded or frame is None:
                break
            count+=1
        seconds=count/fps if math.isfinite(fps) and fps>0 else None
        return {"frames_decoded":count,"output_fps":fps if math.isfinite(fps) else None,
                "duration_seconds":seconds,"covers_last_sample":bool(seconds and seconds+.2>=latest_sample)}
    finally:
        cap.release()


def run_audit(run):
    protocol=load_json(run/"protocol.json")
    if protocol.get("final_test_used") is not False:
        raise ValueError("Run does not declare a protected final test")
    report={"protocol":protocol, "inventory":{p.relative_to(run).as_posix():p.stat().st_size
                                               for p in sorted(run.rglob("*")) if p.is_file()}}
    issues=[]
    def check(label, fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            issues.append(f"{label}: {error}")
            return None
    report["training"]=check("trial log",lambda:trial_audit(run,protocol))
    pseudo=run/"pseudo"
    report["pseudo"]={clip:check(clip,lambda:pose_audit(clip,pseudo)) for clip in EXPECTED}
    reported_counts=check("pseudo counts",lambda:load_json(pseudo/"counts.json"))
    if reported_counts is not None:
        for clip,result in report["pseudo"].items():
            if result is not None and reported_counts.get(clip)!=result["status"]:
                issues.append(f"{clip}: counts.json differs from joint CSV")
    report["pseudo_student"]={
        folder.name:{clip:check(f"{folder.name}/{clip}",lambda:pose_audit(clip,folder,pseudo)) for clip in EXPECTED}
        for folder in sorted(run.glob("pseudo_student_*")) if folder.is_dir()
    }
    actions=check("action JSON",lambda:load_json(pseudo/"action_review.json"))
    candidates=check("action CSV",lambda:csv_rows(pseudo/"action_candidates.csv"))
    if actions is not None and candidates is not None:
        expected = [(clip,float(item["start"]),float(item["end"]),item["label"],item["state"])
                    for clip,group in actions.items() for item in group["segments"]]
        actual = [(r["clip"],float(r["start_s"]),float(r["end_s"]),r["label"],r["state"]) for r in candidates]
        if Counter(actual)!=Counter(expected):
            issues.append("Action CSV differs from action JSON")
        report["candidate_actions"]={clip:dict(Counter(r["label"] for r in candidates if r["clip"]==clip))
                                     for clip in EXPECTED}
    report["videos"]={}
    for clip in EXPECTED:
        with np.load(CACHE/f"{clip}.npz",allow_pickle=False) as z:
            last=float(z["pts_seconds"][-1])
        path=run/f"{clip}_candidates.mp4"
        result = check(path.name,lambda:video_audit(path,last))
        report["videos"][clip]=result
        if not result or not result["covers_last_sample"]:
            issues.append(f"{clip}: missing, undecodable or incomplete candidate video")
    for path in run.glob("*.partial.mp4"):
        issues.append(f"Unfinished candidate video: {path.name}")
    if report["training"] is not None:
        issues.extend(report["training"]["issues"])
    report["issues"]=issues
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=run_audit(args.run)
    text=json.dumps(report,indent=2,allow_nan=False)
    if args.output:
        with args.output.open("x",encoding="utf8") as file:
            file.write(text+"\n")
    else:
        print(text)
    print("Issues:",len(report["issues"]))
