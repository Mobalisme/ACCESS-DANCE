"""Select the target person in a frozen instance segmenter and remove background."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torchvision
from torch.nn import functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn

DEFAULT_PROJECT = Path(__file__).resolve().parents[2]
FULL_SIZE = np.array([624, 540])


def target_mask(detection, target):
    people = detection["labels"] == 1
    masks = detection["masks"][people, 0]
    if len(masks) == 0:
        return None, 0., 0

    torso = [11, 12, 23, 24]
    reliable = np.isfinite(target[torso]).all(axis=-1) & (target[torso, 3]>=.5)
    points = target[torso][reliable, :2]*[1, -1]/FULL_SIZE
    if not len(points):
        return None, 0., len(masks)
    coords = torch.as_tensor(2*points-1, dtype=torch.float32)[None, None].expand(len(masks), -1, -1, -1)
    local = F.max_pool2d(masks[:, None], 5, stride=1, padding=2)
    coverage = F.grid_sample(local, coords, align_corners=False).mean(dim=(1, 2, 3))
    rank = coverage + .05*detection["scores"][people]
    chosen = rank.argmax()
    score = float(coverage[chosen])
    return masks[chosen], score, len(masks)


def crop_mask(mask, box, size):
    box = torch.as_tensor(box, dtype=torch.float32)
    fraction = (torch.arange(size)+.5)/size
    source = box[0:2] + fraction[:, None]*(box[2:4]-box[0:2])
    y, x = torch.meshgrid(2*source[:, 1]/FULL_SIZE[1]-1, 2*source[:, 0]/FULL_SIZE[0]-1, indexing="ij")
    cropped = F.grid_sample(mask[None, None], torch.stack((x,y), dim=-1)[None].float(), align_corners=False)[0,0]
    return ((cropped-.3)/.4).clamp(0,1).numpy()


def retention(plane, alpha, box):
    size = alpha.shape[0]
    points = size*(plane[:, :2]*[1,-1]-box[:2])/(box[2:]-box[:2])
    good = (plane[:, 3]>=.5) & (points>=0).all(axis=1) & (points<size).all(axis=1)
    indices = np.flatnonzero(good)
    xy = np.rint(points[indices]).astype(int).clip(0,size-1)
    kept = np.zeros(len(points), dtype=bool)
    kept[indices] = alpha[xy[:, 1],xy[:, 0]]>=.5
    return good,kept


@torch.inference_mode()
def run(project, rgb_file, frame_file, weights, out, threads):
    sys.path.insert(0, str(project/"access_dance_final/rgb_hpm"))
    from frozen_data import digest, frozen, save_csv, save_json
    rows, _, clocks, _, _ = frozen(project)
    ids = [r["segment_id"] for r in rows]
    with np.load(rgb_file, allow_pickle=False) as data, np.load(frame_file, allow_pickle=False) as frame:
        for source in (data,frame):
            np.testing.assert_array_equal(source["segment_ids"], ids)
            np.testing.assert_array_equal(source["clocks"], clocks)
        rgb, boxes, plane = (data[k] for k in ("rgb", "boxes", "plane"))
        originals = frame["rgb"]
    torch.set_num_threads(threads)
    model = maskrcnn_resnet50_fpn(weights=None,weights_backbone=None,min_size=360,max_size=416,
                                box_score_thresh=.25,box_detections_per_img=24)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    alpha = np.zeros(rgb.shape[:-1], np.float32)
    qc = []
    flat = list(np.ndindex(clocks.shape))
    for start in range(0,len(flat),4):
        positions = flat[start:start+4]
        inputs = [torch.from_numpy(originals[i]).permute(2,0,1).float()/255 for i in positions]
        for (row, step), prediction in zip(positions, model(inputs)):
            target, match, n_people = target_mask(prediction,plane[row, step])
            if target is not None and match>=.35:
                alpha[row, step] = crop_mask(target,boxes[row, step],rgb.shape[2])
            good, kept = retention(plane[row,step], alpha[row,step], boxes[row,step])
            qc.append(dict(segment_id=ids[row], frame=int(clocks[row,step]), detected_people=n_people,
                           target_match=round(match,6), mask_present=int((alpha[row,step]>0).any()),
                           foreground_area=float((alpha[row,step]>=.5).mean()),
                           shoulders_in_crop=int(good[[11,12]].sum()), shoulders_retained=int(kept[[11,12]].sum()),
                           wrists_in_crop=int(good[[15,16]].sum()), wrists_retained=int(kept[[15,16]].sum())))
        if (start+4)%48==0 or start+4>=len(flat):
            print(f"Segmented {len(qc)}/{len(flat)}",flush=True)
    neutral = np.rint(np.array([.485,.456,.406])*255).astype(np.uint8)
    fg = np.rint(rgb*alpha[...,None]+neutral*(1-alpha[...,None])).astype(np.uint8)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"masked_rgb.npz",rgb=fg,alpha=alpha.astype(np.float16),clocks=clocks,segment_ids=ids)
    save_csv(out/"foreground_qa.csv", qc)
    save_json(out/"foreground_manifest.json",dict(
        method="Mask R-CNN ResNet-50 FPN COCO, single target selected by archived visible torso landmarks",
        backgrounds="ImageNet channel mean RGB fill; soft instance matte thresholds 0.3 to 0.7",
        detection=dict(input_wh=[416,360],confidence_floor=.25,minimum_target_torso_agreement=.35),
        weights_sha256=digest(weights), rgb_sha256=digest(rgb_file), full_frames_sha256=digest(frame_file),
        masks=int(sum(r["mask_present"] for r in qc)), total_frames=len(qc),
        retained_shoulders=sum(r["shoulders_retained"] for r in qc), in_crop_shoulders=sum(r["shoulders_in_crop"] for r in qc),
        retained_wrists=sum(r["wrists_retained"] for r in qc), in_crop_wrists=sum(r["wrists_in_crop"] for r in qc),
        torch_version=torch.__version__, torchvision_version=torchvision.__version__))
    print(f"Masks: {sum(r['mask_present'] for r in qc)}/{len(qc)}. Visible wrists retained: "
          f"{sum(r['wrists_retained'] for r in qc)}/{sum(r['wrists_in_crop'] for r in qc)}.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--frames",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    run(a.project,a.rgb,a.frames,a.weights,a.out,a.threads)
