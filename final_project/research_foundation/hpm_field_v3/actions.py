"""Group-held-out positive-example intervention on the archived RTMPose action clips."""
import argparse
from pathlib import Path
import numpy as np

from paths import PROJECT,save_csv,read_csv,write_json
from common import STUDY
from action_probe import pose_paths,describe


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    action=STUDY/"action"
    rows=read_csv(action/"split.csv")
    labels={r["action_name"]:int(r["action_id"]) for r in read_csv(PROJECT/"access_dance_final/annotations/label_definitions.csv")}
    inverse={v:k for k,v in labels.items()}
    assert len(labels)==30
    with np.load(action/"poses_2d.npz") as z:
        pose,_=pose_paths(z["rtmpose"])
        feat=describe(pose,z["clocks"])
    y=np.array([labels[r["action"]] for r in rows])
    old=np.array([r["split"]=="train" for r in rows])
    groups=np.array([r["group"] for r in rows])
    targets=np.isin(y,[labels["Arm Cross"],labels["Forward Reach"]])
    segments={r["segment_id"]:r for r in read_csv(PROJECT/"research_foundation/motion_labels_v3/segments.csv")}
    points=[];classes=[];folds=[]
    for held,source in (("stop_1","stop_2"),("stop_2","stop_1")):
        test=groups==held
        positive=np.flatnonzero((groups==source)&targets)
        control=np.flatnonzero((groups==source)&~targets)[:len(positive)]
        assert len(positive)==len(control)==2 and len(np.unique(y[positive]))==2
        for method,added in (("original",[]),("two_controls",control),("two_positive",positive)):
            train=old.copy();train[added]=True
            assert not set(groups[train]).intersection(groups[test])
            x=(feat-feat[train].mean(0))/feat[train].std(0).clip(.001)/np.sqrt(feat.shape[1])
            Y=np.eye(30)[y[train]];gram=x[train]@x[train].T
            coef=np.linalg.solve(gram+np.eye(train.sum()),Y-Y.mean(0))
            scores=x[test]@x[train].T@coef+Y.mean(0)
            present=np.unique(y[train]);pred=present[scores[:,present].argmax(-1)]
            folds.append(dict(held=held,method=method,ntrain=int(train.sum()),tested=int(test.sum()),
                    hits=int((pred==y[test]).sum()),added=" ".join(rows[i]["segment"] for i in added)))
            for name,k in labels.items():
                select=y[test]==k
                classes.append(dict(held=held,method=method,label=name,train=int((y[train]==k).sum()),
                                    count=int(select.sum()),hits=int((pred[select]==k).sum())))
            for i,k in zip(np.flatnonzero(test),pred):
                seg=segments[rows[i]["segment"]]
                points.append(dict(held=held,method=method,segment=rows[i]["segment"],truth=inverse[y[i]],prediction=inverse[k],
                                   start=int(seg["start_frame"]),stop=int(seg["stop_frame_exclusive"])))
    save_csv(out/"results.csv",folds);save_csv(out/"class_support.csv",classes);save_csv(out/"predictions.csv",points)
    write_json(out/"protocol.json",dict(labels=labels,model="V2 train-standardized ridge, RTMPose joints",
        unit="labeled choreography segment",recordings=1,selection="prespecified two positive segments in other stop group"))
    print(folds)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);run(p.parse_args().out)
