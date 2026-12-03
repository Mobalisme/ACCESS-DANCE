"""Replay parity across scores, histories, selected settings and all trained parameters."""
import argparse
import json
from pathlib import Path
import torch
from paths import read_csv,write_json


def compare(reference,replay,out):
    timing={"seconds","fit_s","cached_ms_frame","encoder_ms_frame","decode_ms_frame","rank_ms_frame"}
    checks={}
    for group in ("audit","coefficients","frozen_verified","ranking","transfer","competition","layout_controls","actions"):
        for path in sorted((reference/group).glob("*.csv")):
            b=replay/group/path.name
            left,right=read_csv(path),read_csv(b)
            assert len(left)==len(right)
            for i,(r,s) in enumerate(zip(left,right,strict=True)):
                for k in r.keys()-timing:
                    if r[k]!=s[k]:
                        raise AssertionError((path.name,i,k,r[k],s[k]))
            checks[f"{group}/{path.name}"]=len(left)
    for group in ("frozen_verified","ranking","competition","transfer"):
        a=group+"/locked.json"
        assert json.loads((reference/a).read_text())==json.loads((replay/a).read_text())
    def equal(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:equal(a[k],b[k])
        else:torch.testing.assert_close(a,b,rtol=0,atol=0)
    states=list(replay.glob("*/*.pt"))
    for b in states:
        a=reference/b.relative_to(replay)
        equal(torch.load(a,weights_only=True),torch.load(b,weights_only=True))
    write_json(out,dict(exact_numeric_rows=checks,total_rows=sum(checks.values()),tensor_artifacts=len(states),
                       timing_columns_excluded=sorted(timing)))
    print("exact replay",len(checks),"tables,",sum(checks.values()),"rows,",len(states),"tensor files")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("reference","replay","out"):p.add_argument(k,type=Path)
    a=p.parse_args();compare(a.reference,a.replay,a.out)
