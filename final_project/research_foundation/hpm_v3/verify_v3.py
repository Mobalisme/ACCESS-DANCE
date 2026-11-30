"""Cross-check paired decisions, the archived media and source leakage gates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from independent_v3 import validate_rows
from experiment import digest, read, write_csv


def verify(project, out, external):
    result=json.loads((out/"real_results.json").read_text(encoding="utf-8"))
    names=result["labels"]
    assert len(names)==12 and len(result["folds"])==11
    rows=read(out/"predictions.csv")
    comparisons=[]
    main="C_relationship_mlp"
    reference={row["segment_id"]:row for row in rows if row["model"]==main}
    for key,run in result["runs"].items():
        pred=[row for row in rows if row["model"]==key]
        assert len(pred)==len({r["segment_id"] for r in pred})==49
        assert int(np.array(run["confusion_true_rows"]).sum())==49
        assert sum(int(r["correct"]) for r in pred)==run["correct"]==int(np.trace(run["confusion_true_rows"]))
        assert run["correct"]==result["runs"][main]["correct"]+run["fixed"]-run["broken"]
        if key.startswith(("v3_residual","v3_integrated")) and "ordered" not in key:
            assert all(r["residual_zero_start_verified"] for r in run["folds"])
            for row in pred:
                if row["changed"]=="1":
                    old=reference[row["segment_id"]]["correct"]=="1"
                    new=row["correct"]=="1"
                    comparisons.append(dict(**row,outcome="fixed" if new else "broken" if old else "changed_wrong_label"))
    for entry in result["trace_index"]:
        with np.load(out/entry["file"],allow_pickle=False) as d:
            assert list(d["frame_ids"])==entry["frame_ids"]
            p=d["logits"].reshape(-1).copy()
            p[result["untrained_ids"]]=-1e4
            assert names[int(p.argmax())]==entry["prediction"]
            for name in [field for field in d.files if field.endswith("_weights") and field.startswith("scale")]:
                assert np.allclose(d[name].sum(-1),1.,atol=2e-6)
    depth=json.loads((out/"depth_results.json").read_text(encoding="utf-8"))
    assert not set(depth["training_seeds"]) & set(depth["test_seeds"])
    for condition in ("standard","stress"):
        assert len({v[condition]["oracle_all_cm"] for v in depth["methods"].values()})==1
    assets=json.loads((external/"external_acquisition.json").read_text(encoding="utf-8"))
    assert len({r["person_id"] for r in assets})==2
    for entry in assets:
        assert digest(external/entry["local_file"])==entry["sha256"]
    trial=dict(recording_group_id="recording_A", recording_id="original", performer_group="person01",
               split="train",video_sha256="a"*64)
    tests={}
    for key,staged in (
        ("same_person",dict(recording_group_id="B",performer_group="person01",video_sha256="b"*64)),
        ("same_recording",dict(recording_group_id="recording_A",performer_group="person02",video_sha256="b"*64)),
        ("same_bytes",dict(recording_group_id="B",performer_group="person02",video_sha256="a"*64)),
    ):
        item=dict(trial,recording_id="separate",split="final_test")
        item.update(staged)
        try:
            validate_rows([trial,item])
        except ValueError:
            tests[key]=True
        else:
            raise AssertionError(key)
    for filename in ("v3_paired_frozen.pt","v3_continuous_frozen.pt"):
        ckpt=torch.load(out/filename,map_location="cpu",weights_only=True)
        assert ckpt["development_result_hash"]==digest(out/"real_results.json")
        assert ckpt["audit"]["parameter_change"]["main"]==0
    write_csv(out/"paired_changes.csv",comparisons)
    (out/"release_checks.json").write_text(json.dumps(dict(
        prediction_conditions=len(result["runs"]), segments=49, trace_files=len(result["trace_index"]),
        same_candidate_bank_verified=True, transfer_media_files=len(assets), split_leakage_rejected=tests,
    ),indent=2),encoding="utf-8")
    print(f"Verified {len(result['runs'])} conditions, {len(result['trace_index'])} traces, and {len(assets)} external files")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("project","out","external"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    verify(args.project,args.out,args.external)
