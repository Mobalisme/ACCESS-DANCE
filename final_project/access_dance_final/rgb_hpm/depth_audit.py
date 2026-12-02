"""Measure relative score drift, not reconstruction error, on the aligned crop."""
import argparse
from pathlib import Path

import numpy as np

from frozen_data import save_csv, save_json


def run(rgb, depth, out):
    with np.load(rgb,allow_pickle=False) as a, np.load(depth,allow_pickle=False) as b:
        ids,clocks,boxes,plane=(a[k] for k in ("segment_ids","clocks","boxes","plane"))
        np.testing.assert_array_equal(ids,b["segment_ids"])
        np.testing.assert_array_equal(clocks,b["clocks"])
        depth_mid=b["depth_low"]+b["depth_high"]
        width=b["depth_high"]-b["depth_low"]
        maps=b["depth_crop"]
        raw=b["relative_depth"]
        frame_ids=b["frames"]
    table=[]
    for i,seg in enumerate(ids):
        median_width=max(float(np.median(width[i])),1e-8)
        table.append(dict(segment_id=str(seg),frame_ids="|".join(map(str,clocks[i])),
                    within_segment_depth_range_ratio=float(np.max(width[i])/max(np.min(width[i]),1e-8)),
                    median_consecutive_midpoint_shift_over_range=float(np.median(abs(np.diff(depth_mid[i]/2)))/median_width),
                    median_consecutive_normalized_pixel_change=float(np.median(np.abs(np.diff(maps[i],axis=0))))))
    save_csv(out/"relative_depth_variability.csv",table)
    save_json(out/"relative_depth_variability.json",dict(
        depth_range_ratio_segment_median=float(np.median([r["within_segment_depth_range_ratio"] for r in table])),
        depth_range_ratio_segment_max=float(np.max([r["within_segment_depth_range_ratio"] for r in table])),
        midpoint_shift_segment_median=float(np.median([r["median_consecutive_midpoint_shift_over_range"] for r in table])),
        normalized_pixel_change_segment_median=float(np.median([r["median_consecutive_normalized_pixel_change"] for r in table])),
        caveat="These statistics combine subject motion, changing ROI and estimator scale variation; no metric depth truth."))
    chosen=[(i,j) for i,key in enumerate(ids) if key in {"V3_12","V3_13","V3_30","V3_31","V3_43","V3_44"} for j in range(clocks.shape[1])]
    where=tuple(np.array([ij[k] for ij in chosen]) for k in (0,1))
    loc=np.searchsorted(frame_ids,clocks[where])
    np.savez_compressed(out/"relative_depth_cases.npz",segments=ids[where[0]],frames=clocks[where],
                        relative_score=raw[loc],crop_normalized_score=maps[where],crop_boxes=boxes[where],
                        pose_2d_pixel_y_up=plane[where])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--depth",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    run(a.rgb,a.depth,a.out)
