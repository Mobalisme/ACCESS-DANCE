"""Freeze the paired V3 model and enforce recording and performer held-out gates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_v3 import HEX, INTEGRATED, MAIN, trainer
from benchmark import fit
from experiment import Classifier, digest, load_raw, metrics, read, sample, source_data, suppression, write_csv
from model_v3 import ResidualV3


def validate_rows(rows, development_groups=(), development_people=()):
    development_groups={name.strip().casefold() for name in development_groups}
    development_people={name.strip().casefold() for name in development_people}
    provenance = {key:{} for key in ("recording_group_id","performer_group","video_sha256")}
    seen = set()
    for row in rows:
        partition = row["split"]
        if partition not in ("train","development","final_test"):
            raise ValueError(f"Unknown partition {partition}")
        if row["recording_id"] in seen:
            raise ValueError(f"Repeated recording_id: {row['recording_id']}")
        seen.add(row["recording_id"])
        for key, table in provenance.items():
            value = row[key].strip().casefold()
            if not value:
                raise ValueError(f"Missing {key}")
            if key=="video_sha256" and (len(value)!=64 or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError(f"Invalid {key}")
            if value in table and partition!=table[value]:
                raise ValueError(f"{key} appears in two splits: {value}")
            table[value]=partition
        if partition=="final_test" and (
                row["recording_group_id"].strip().casefold() in development_groups
                or row["performer_group"].strip().casefold() in development_people):
            raise ValueError("Final test reuses a known development recording or performer group")


def seal(project,out):
    raw,v3,definitions,rows,f,xyz,c=source_data(project)
    result=json.loads((out/"real_results.json").read_text(encoding="utf-8"))
    assert result["pose_sha256"]==digest(raw) and result["window_sha256"]==digest(v3/"segments.csv")
    x,p,_=sample(f,xyz,c,rows)
    labels=torch.tensor([int(r["study_id"]) for r in rows])
    ix=np.arange(len(x))
    main,_,_,_=fit(MAIN,x,p,labels,ix,14,True,42,None)
    bank=torch.load(project/"research_foundation/hpm_v2/run/depth_multiple.pt",weights_only=True)
    ranker=torch.load(out/"rank_temporal.pt",weights_only=True)
    videos=read(project/"research_foundation/v1/video_registry.csv")
    for name,options,file in (
        ("v3_integrated_frozen",INTEGRATED,"v3_paired_frozen.pt"),
        ("v3_residual_continuous_frozen",HEX,"v3_continuous_frozen.pt"),
    ):
        torch.manual_seed(42)
        model=ResidualV3(main,options,dict(bank=bank,ranker=ranker))
        # Only used to check zero initialization and final loss, never for model selection.
        _,audit=trainer(model,x,p,labels,ix,ix,14,residual=True)
        torch.save(dict(state=model.state_dict(), model_id=name, options=options,
                        labels=result["labels"], train_ids=labels.unique().tolist(),
                        development_groups=sorted({r["recording_group_id"] for r in rows}),
                        development_people=["access_dance_original_central_performer"],
                        development_video_hashes=[r["sha256"].lower() for r in videos],
                        source_pose_hash=digest(raw), development_result_hash=digest(out/"real_results.json"),
                        audit=audit),out/file)


def score(project,checkpoint,registry_file,manifest_path,out):
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    registry=read(registry_file)
    validate_rows(registry,saved["development_groups"],saved["development_people"])
    manifest=json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if manifest.get("used_for_training_or_development") is not False or manifest.get("media_kind")!="camera_video":
        raise ValueError("Final scoring requires a camera recording excluded from development")
    subset=[r for r in registry if r["recording_id"]==manifest["recording_id"] and r["split"]=="final_test"]
    if len(subset)!=1:
        raise ValueError("Register the final recording first")
    media,pose,annotations=(manifest_path.parent / manifest[k] for k in ("video","raw_pose","segments"))
    video_hash,pose_hash=digest(media),digest(pose)
    if video_hash.casefold()!=subset[0]["video_sha256"].casefold():
        raise ValueError("Media hash disagrees with registry")
    if video_hash in saved["development_video_hashes"] or pose_hash==saved["source_pose_hash"]:
        raise ValueError("Development media/pose cannot be scored as final")
    raw_rows=read(annotations)
    if not raw_rows or any(row["review_status"]!="approved" for row in raw_rows):
        raise ValueError("Final annotations must be approved before inference")
    if len({row["segment_id"] for row in raw_rows})!=len(raw_rows):
        raise ValueError("Segment IDs must be unique")
    study=[int(r["study_id"]) for r in raw_rows]
    if any(not 0<=i<12 for i in study):
        raise ValueError("Unknown study ID")
    allowed=saved["train_ids"]
    entries=[r for r,i in zip(raw_rows,study) if i in allowed]
    skipped=[r["segment_id"] for r,i in zip(raw_rows,study) if i not in allowed]
    if not entries:
        raise ValueError("No reviewed examples of trained labels")
    bank={k.removeprefix("branch.bank."):v for k,v in saved["state"].items() if k.startswith("branch.bank.")}
    ranker={k.removeprefix("branch.ranker."):v for k,v in saved["state"].items() if k.startswith("branch.ranker.")}
    net=ResidualV3(Classifier(MAIN),saved["options"],dict(bank=bank,ranker=ranker))
    net.load_state_dict(saved["state"])
    net.eval()
    x,p,_=sample(*load_raw(project,pose),entries)
    with torch.no_grad():
        refined,trace=net(x,p,inspect=True)
        old,new=(z.masked_fill(suppression(allowed),-1e4).argmax(-1).numpy()
                 for z in (trace["main_logits"],refined))
    actual=np.array([int(r["study_id"]) for r in entries])
    names=saved["labels"]
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"predictions.csv", [dict(segment=row["segment_id"],actual=names[a],
              relation=names[b],v3=names[c]) for row,a,b,c in zip(entries,actual,old,new)])
    (out/"results.json").write_text(json.dumps(dict(
        recording_id=subset[0]["recording_id"],performer=subset[0]["performer_group"],
        checkpoint=digest(checkpoint), model=saved["model_id"], media_sha256=video_hash, pose_sha256=pose_hash,
        untrained_segments=skipped, relation=metrics(actual,old), v3=metrics(actual,new),
        fixed=int(((old!=actual)&(new==actual)).sum()),broken=int(((old==actual)&(new!=actual)).sum()),
        full_12_label_accuracy=float((new==actual).mean()) if len(set(actual))==12 else None,
    ),indent=2),encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="command",required=True)
    for name,args in (("seal",("project","out")),("registry",("registry_file",)),
                      ("score",("project","checkpoint","registry_file","manifest","out"))):
        cmd=sub.add_parser(name)
        for arg in args:
            cmd.add_argument(arg,type=Path)
    a=cli.parse_args()
    torch.set_num_threads(1)
    if a.command=="seal":
        seal(a.project,a.out)
    elif a.command=="registry":
        validate_rows(read(a.registry_file))
    else:
        score(a.project,a.checkpoint,a.registry_file,a.manifest,a.out)
