"""Normalize BABEL intervals and count independently supported project labels."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from pose_data import WORK,write_json


FIELDS=("dataset_id","recording","person","segment_id","start_s","end_s","label","source_label",
        "source_categories","annotation_method","dataset_origin","reference_source","official_split",
        "split","split_group","license","motion_feature","granularity")


def catalog(path):
    data=json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data,list) or len(data)!=30 or not all(isinstance(v,str) and v for v in data):
        raise ValueError("Expected the unchanged 30 action names as a JSON array")
    if len(set(data))!=30:
        raise ValueError("Duplicate action names")
    return data


def csv_read(path):
    with path.open(newline="",encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def normalize_babel(root,approved,labels):
    mapping={}
    if approved:
        for row in csv_read(approved):
            key=row["proc_label"].strip().casefold()
            label=row["access_label"]
            if row["status"]!="reviewed_exact" or label not in labels or key in mapping:
                raise ValueError(f"Invalid or repeated reviewed mapping: {row}")
            mapping[key]=label
    seen={}
    result=[]
    for file,role in (("train.json","train"),("val.json","dev"),("test.json","test")):
        path=root/file
        if not path.is_file():
            raise FileNotFoundError(f"Missing official BABEL split: {path}")
        raw=json.loads(path.read_text(encoding="utf-8-sig"))
        for key,entry in raw.items():
            identifier=f"babel/{entry.get('babel_sid',key)}"
            feature=entry.get("feat_p","")
            group=feature or identifier
            if group in seen and seen[group]!=role:
                raise ValueError(f"BABEL recording crosses official splits: {group}")
            seen[group]=role
            duration=float(entry["dur"])
            if not math.isfinite(duration) or duration<=0:
                continue
            full_time=entry.get("seq_ann") or {}
            frame_time=entry.get("frame_ann") or {}
            update=frame_time.get("labels",[])
            if not update and full_time.get("mul_act") is False and len(full_time.get("labels",[]))==1:
                update=full_time["labels"]
                granularity="sequence"
            else:
                granularity="frame_interval"
            for i,row in enumerate(update):
                a,b=((0.,duration) if granularity=="sequence" else (float(row["start_t"]),float(row["end_t"])))
                if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b<=duration+1e-3):
                    raise ValueError(f"Invalid interval {identifier}/{i}: {(a,b,duration)}")
                normalized=row.get("proc_label") or ""
                result.append(dict(
                    dataset_id="babel",recording=identifier,person="",segment_id=row.get("seg_id") or f"{identifier}/{i}",
                    start_s=a,end_s=min(b,duration),label=mapping.get(normalized.strip().casefold(),""),
                    source_label=row.get("raw_label") or normalized,source_categories=json.dumps(row.get("act_cat") or []),
                    annotation_method="human labels on mocap",dataset_origin="public",reference_source="human",
                    official_split=file,split=role,split_group=group,license="BABEL non-commercial research license",
                    motion_feature=feature,granularity=granularity,
                ))
    return result


def coverage(rows,labels):
    by=defaultdict(list)
    for row in rows:
        tag=row.get("label","")
        if tag not in labels:
            continue
        source=row["reference_source"]
        key=(tag,source,row["split"],row["recording"],row["person"])
        a,b=float(row["start_s"]),float(row["end_s"])
        if not (math.isfinite(a) and math.isfinite(b) and 0<=a<b):
            raise ValueError(f"Invalid action interval {key}")
        by[key].append((a,b))
    report={}
    for label in labels:
        report[label]={}
        for source in ("human","pseudo","mocap","synthetic"):
            found=[(key,intervals) for key,intervals in by.items() if key[:3]==(label,source,"train")]
            n=0
            for _,intervals in found:
                end=-1.
                for a,b in sorted(intervals):
                    n+=int(a>=end)
                    end=max(end,b)
            report[label][source]=dict(merged_train_intervals=n,
                independent_recordings=len({key[3] for key,_ in found}),
                confirmed_person_ids=len({key[4] for key,_ in found if key[4]}),
                recordings_with_unknown_person=len({key[3] for key,_ in found if not key[4]}))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--babel",type=Path)
    parser.add_argument("--mapping",type=Path)
    parser.add_argument("--catalog",type=Path)
    parser.add_argument("--project-actions",type=Path,nargs="*",default=[])
    args=parser.parse_args()
    args.out.resolve().relative_to(WORK.resolve())
    if (args.mapping or args.project_actions) and not args.catalog:
        parser.error("Supply the canonical --catalog for reviewed mapping or project label counts")
    args.out.mkdir(parents=True,exist_ok=False)
    names=catalog(args.catalog) if args.catalog else []
    rows=[]
    if args.babel:
        rows=normalize_babel(args.babel,args.mapping,names)
        with (args.out/"babel_intervals.csv").open("x",newline="",encoding="utf8") as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    original=rows+[row for path in args.project_actions for row in csv_read(path)]
    write_json(args.out/"action_coverage.json",dict(
        catalog_loaded=bool(names),inputs=[str(p) for p in args.project_actions],
        babel_interval_count=len(rows),babel_unmapped=sum(not row["label"] for row in rows),
        training_support=coverage(original,names),
        uncertainty="Overlapping intervals merged by label, provenance, split and recording/person; BABEL person identity unknown.",
    ))
