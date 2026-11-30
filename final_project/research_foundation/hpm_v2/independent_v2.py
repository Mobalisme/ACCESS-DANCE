"""Seal a development-selected V2 model and score only separately reviewed recordings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark import SPECS, fit
from experiment import digest, load_raw, metrics, read, sample, source_data, suppression, write_csv
from model_v2 import HPMV2


def seal(project, output):
    raw, v3, labels, segments, frames, xyz, conf = source_data(project)
    report = json.loads((output / "real_results.json").read_text(encoding="utf-8"))
    if report["windows_sha256"] != digest(v3 / "segments.csv") or report["pose_sha256"] != digest(raw):
        raise ValueError("Data sources changed after the reported experiment")
    options = ("concat","residual","fixed","gated","adaptive","temporal","ordered_concat","ordered_concat_no_edges")
    chosen = max(options, key=lambda name: (report["runs"][name]["macro_f1"], report["runs"][name]["accuracy"]))
    x, p30, _ = sample(frames, xyz, conf, segments)
    target = torch.tensor([int(row["study_id"]) for row in segments])
    model, _, _, audit = fit(chosen, x, p30, target, np.arange(len(target)), report["epochs"], True,
                             report["seed"], output / "depth_directional.pt")
    development_media = read(project / "research_foundation/v1/video_registry.csv")
    torch.save(dict(
        model=chosen, spec=SPECS[chosen], state=model.state_dict(),
        labels=[row["label_name"] for row in labels], trainable_study_ids=target.unique().tolist(),
        development_groups=sorted(set(row["recording_group_id"] for row in segments)),
        development_video_sha256=[row["sha256"].casefold() for row in development_media],
        development_pose_sha256=digest(raw), training=audit,
        development_result_sha256=digest(output / "real_results.json"),
    ), output / "frozen_v2.pt")
    print(f"Frozen V2 architecture selected by development Macro F1: {chosen}")


def evaluate(project, checkpoint, manifest_path, output):
    known = torch.load(checkpoint, map_location="cpu", weights_only=True)
    input_data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    group = input_data.get("recording_group_id")
    if not group or group in known["development_groups"] or input_data.get("used_for_training_or_development") is not False:
        raise ValueError("The test recording must be held out of model development")
    video, pose, csv_path = (manifest_path.parent / input_data[key] for key in ("video","raw_pose","segments"))
    if digest(video) in known["development_video_sha256"] or digest(pose) == known["development_pose_sha256"]:
        raise ValueError("The source video or poses match development data")
    rows = read(csv_path)
    if not rows or any(row.get("review_status") != "approved" for row in rows):
        raise ValueError("Provide separate reviewed labels before evaluation")
    ids = [int(row["study_id"]) for row in rows]
    if any(not 0 <= index < 12 for index in ids):
        raise ValueError("Unexpected label id")
    if len({row["segment_id"] for row in rows}) != len(rows):
        raise ValueError("Segment IDs must be unique")
    active_ids = known["trainable_study_ids"]
    accepted = [row for row, i in zip(rows,ids) if i in active_ids]
    excluded = [row["segment_id"] for row,i in zip(rows,ids) if i not in active_ids]
    if not accepted:
        raise ValueError("No samples for the checkpoint's trained labels")
    x, p30, _ = sample(*load_raw(project,pose), accepted)
    net = HPMV2(**known["spec"])
    net.load_state_dict(known["state"])
    net.eval()
    with torch.no_grad():
        logits, _ = net(x,p30)
        pred = logits.masked_fill(suppression(active_ids),-1e4).argmax(-1).tolist()
    truth = [int(row["study_id"]) for row in accepted]
    result = metrics(truth,pred)
    output.mkdir(parents=True,exist_ok=False)
    labels = known["labels"]
    write_csv(output / "predictions.csv",[
        dict(segment_id=row["segment_id"],label=labels[a],predicted=labels[b],correct=int(a==b))
        for row,a,b in zip(accepted,truth,pred)
    ])
    (output / "results.json").write_text(json.dumps(dict(
        checkpoint_sha256=digest(checkpoint), recording_group_id=group, performer_group=input_data.get("performer_group"),
        video_sha256=digest(video), labels_sha256=digest(csv_path), result_for_supported_labels=result,
        not_scored=excluded, full_12_label_accuracy=result["accuracy"] if len(set(truth))==12 else None,
    ),indent=2),encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command",required=True)
    for mode, fields in (("seal",("project","output")), ("evaluate",("project","checkpoint","manifest","output"))):
        p = sub.add_parser(mode)
        for field in fields:
            p.add_argument(field,type=Path)
    a = cli.parse_args()
    torch.set_num_threads(1)
    if a.command=="seal":
        seal(a.project,a.output)
    else:
        evaluate(a.project,a.checkpoint,a.manifest,a.output)
