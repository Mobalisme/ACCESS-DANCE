"""Pick the center foreground performer using RGB detections in this fixed shot."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection import maskrcnn_resnet50_fpn


@torch.inference_mode()
def run(frame_file, weights, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=360, max_size=416,
                                box_score_thresh=.35, box_detections_per_img=24)
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    model.eval()
    with np.load(frame_file,allow_pickle=False) as bundle:
        frames, ids = bundle["frames"], bundle["ids"]
    height, width = frames.shape[1:3]
    chosen, detector_scores, candidate_counts = [], [], []
    for begin in range(0,len(ids),4):
        batch = [torch.from_numpy(im).permute(2,0,1).float()/255 for im in frames[begin:begin+4]]
        for idx,detection in enumerate(model(batch),begin):
            boxes = detection["boxes"]
            center_x = (boxes[:,0]+boxes[:,2])/2/width
            bottom = boxes[:,3]/height
            valid = (detection["labels"]==1) & ((center_x-.5).abs()<.2) & (bottom>=.67)
            if not valid.any():
                raise ValueError(f"No person meets the center-foreground rule in frame {ids[idx]}.")
            scores = (boxes[:,3]-boxes[:,1])/height + .4*bottom - 2.5*(center_x-.5).abs()
            best = scores.masked_fill(~valid,-torch.inf).argmax()
            chosen.append(boxes[best].numpy())
            detector_scores.append(float(detection["scores"][best]))
            candidate_counts.append(int(valid.sum()))
    np.savez_compressed(out, ids=ids, boxes=chosen, detector_scores=detector_scores, candidate_counts=candidate_counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    run(a.frames,a.weights,a.out)
