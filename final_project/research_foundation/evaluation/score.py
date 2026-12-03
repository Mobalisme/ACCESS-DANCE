"""Score comparable pose or action exports against a single frozen reference."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


POSE_ID=("recording","person","frame","joint")
ACTION_ID=("recording","person","segment_id")
SOURCES={"human","public","synthetic","pseudo"}
SPLITS={"train","dev","test"}
VISIBILITIES={"visible","occluded","unknown"}


def read_table(path,fields):
    with path.open(newline="",encoding="utf-8-sig") as file:
        reader=csv.DictReader(file)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {', '.join(fields)}")
        return list(reader)


def index(rows,fields):
    result={}
    for row in rows:
        key=tuple(row[col].strip() for col in fields)
        if any(not value for value in key) or key in result:
            raise ValueError(f"Missing or duplicated evaluation ID {key}")
        result[key]=row
    return result


def select(reference,fields,split,source):
    groups={}
    for row in reference:
        role=row["split"]
        if role not in SPLITS or row["reference_source"] not in SOURCES or not row["split_group"]:
            raise ValueError("Invalid split/reference source/independence group")
        groups.setdefault(row["split_group"],set()).add(role)
    if any(len(roles)>1 for roles in groups.values()):
        raise ValueError("A recording/participant group crosses data splits")
    selected=[row for row in reference if row["split"]==split and row["reference_source"]==source]
    filtered=index(selected,fields)
    if not filtered:
        raise ValueError(f"No reference rows for {split}/{source}")
    return filtered


def parse_xy(row):
    if not row or not row["x_px"] or not row["y_px"]:
        return None
    point=(float(row["x_px"]),float(row["y_px"]))
    return point if all(map(math.isfinite,point)) else None


def pose_metrics(rows):
    distances=[distance for distance,_,_ in rows if distance is not None]
    normalized=[distance/scale for distance,scale,_ in rows if distance is not None]
    return dict(reference_count=len(rows),prediction_count=len(distances),coverage=len(distances)/len(rows),
                mean_source_px=mean(distances) if distances else None,
                mean_normalized_error=mean(normalized) if normalized else None,
                median_normalized_error=median(normalized) if normalized else None,
                pck_at_005=sum(error<=.05 for error in normalized)/len(rows),
                pck_at_010=sum(error<=.10 for error in normalized)/len(rows))


def score_pose(ref,pred,split,source):
    trial=index(pred,POSE_ID)
    truth=select(ref,POSE_ID,split,source)
    metrics=[]
    for key,row in truth.items():
        target=parse_xy(row)
        if target is None:
            continue
        if row["visibility"] not in VISIBILITIES:
            raise ValueError(f"Unknown visibility on {key}")
        scale=float(row["scale_px"])
        if not math.isfinite(scale) or scale<=0:
            raise ValueError(f"Invalid ground-truth scale on {key}")
        point=parse_xy(trial.get(key))
        metrics.append((key,math.dist(point,target) if point is not None else None,scale,row["visibility"]))
    if not metrics:
        raise ValueError("No scorable annotated joints")
    def summary(subset):
        return pose_metrics([item[1:] for item in subset])
    breakdown={}
    for col,label in ((0,"recording"),(1,"person"),(3,"joint")):
        breakdown[label]={v:summary([m for m in metrics if m[0][col]==v]) for v in sorted({m[0][col] for m in metrics})}
    breakdown["visibility"]={v:summary([m for m in metrics if m[3]==v]) for v in sorted({m[3] for m in metrics})}
    return dict(overall=summary(metrics),by=breakdown,unscorable_reference=len(truth)-len(metrics),
                score_space="original recording px; normalized by provided annotated per-frame scale",
                missing_prediction_policy="PCK miss; location errors conditional on coverage")


def boundaries(row):
    start,end=float(row["start_s"]),float(row["end_s"])
    if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end):
        raise ValueError("Invalid presentation time interval")
    return start,end


def score_actions(ref,pred,labels,split,source):
    if len(labels)!=30 or len(set(labels))!=30 or not all(isinstance(label,str) and label for label in labels):
        raise ValueError("Pass the canonical 30 unique action names as a JSON list")
    truth=select(ref,ACTION_ID,split,source)
    predictions=index(pred,ACTION_ID)
    covered=set(labels)
    confusion={label:Counter() for label in labels}
    per_recording={}
    per_person={}
    for key,row in truth.items():
        expected=row["label"]
        if expected not in covered:
            raise ValueError(f"Unknown reference label {expected}")
        candidate=predictions.get(key)
        actual="__missing__"
        ref_interval=boundaries(row)
        if candidate:
            trial_interval=boundaries(candidate)
            if any(abs(a-b)>1e-6 for a,b in zip(ref_interval,trial_interval)):
                raise ValueError(f"Prediction did not use the same real-time window: {key}")
            actual=candidate["label"] or "__missing__"
            if actual!="__missing__" and actual not in covered:
                raise ValueError(f"Unknown predicted label {actual}")
        confusion[expected][actual]+=1
        for groups,key_value in ((per_recording,key[0]),(per_person,key[1])):
            groups.setdefault(key_value,Counter())[expected,actual]+=1
    class_result={}
    for label in labels:
        tp=confusion[label][label]
        actual=sum(group[label] for group in confusion.values())
        support=sum(confusion[label].values())
        class_result[label]=dict(support=support,predictions=actual,recall=tp/support if support else None,
                                 precision=tp/actual if actual else None,f1=2*tp/(actual+support) if support else None)
    all_scores=[r["f1"] for r in class_result.values() if r["f1"] is not None]
    def group_metrics(groups):
        result={}
        for name,pairs in groups.items():
            true=Counter()
            called=Counter()
            for (expected,actual),count in pairs.items():
                true[expected]+=count
                called[actual]+=count
            size=sum(true.values())
            result[name]=dict(segments=size,
                              accuracy=sum(pairs[label,label] for label in true)/size,
                              macro_f1=mean(2*pairs[label,label]/(true[label]+called[label]) for label in true),
                              class_count_with_reference=len(true))
        return result
    return dict(segments=len(truth),accuracy=sum(confusion[k][k] for k in labels)/len(truth),
                macro_f1=mean(all_scores),class_count_with_reference=len(all_scores),classes=class_result,
                missing_predictions=sum(group["__missing__"] for group in confusion.values()),confusion=confusion,
                by_recording=group_metrics(per_recording),by_person=group_metrics(per_person))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("pose","actions"))
    parser.add_argument("reference",type=Path)
    parser.add_argument("prediction",type=Path)
    parser.add_argument("--split",choices=("dev","test"),required=True)
    parser.add_argument("--source",choices=sorted(SOURCES),required=True)
    parser.add_argument("--labels",type=Path)
    args=parser.parse_args()
    meta=("split","split_group","reference_source")
    if args.task=="pose":
        dims=POSE_ID+("x_px","y_px")
        ref=read_table(args.reference,dims+meta+("visibility","scale_px"))
        pred=read_table(args.prediction,dims)
        result=score_pose(ref,pred,args.split,args.source)
    else:
        if args.labels is None:
            parser.error("--labels is required for actions")
        labels=json.loads(args.labels.read_text(encoding="utf-8-sig"))
        dims=ACTION_ID+("start_s","end_s","label")
        result=score_actions(read_table(args.reference,dims+meta),read_table(args.prediction,dims),
                             labels,args.split,args.source)
    print(json.dumps(dict(task=args.task,split=args.split,reference_source=args.source,metrics=result),
                     indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
