"""Check the outputs of a fresh reproduce.ps1 run against an earlier experiment."""
import argparse
import hashlib
import json
from pathlib import Path

def main(root,replay):
    paths=['data/manifest.json','evaluated/metrics.csv','evaluated_417/metrics.csv','evaluated_418/metrics.csv',
           'single_image_check/xy.json','track_a_replay/joints_2d.csv','action/split.csv',
           'action/action_metrics.csv','action/fusion_metrics.csv','action/fusion_per_class.csv',
           'diagnostics/candidates.csv','diagnostics/subpixel.csv','diagnostics/synthetic_test.csv']
    result={}
    for name in paths:
        original=(root/name).read_bytes()
        repeat=(replay/name).read_bytes()
        if original!=repeat:
            raise ValueError(f'Replay mismatch: {name}')
        result[name]=hashlib.sha256(original).hexdigest()
    (root/'replay_verification.json').write_text(json.dumps(dict(result='all matched byte for byte',sha256=result),indent=2))
    print('Verified identical numeric outputs:',len(result))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('replay',type=Path)
    a=p.parse_args()
    main(a.root,a.replay)
