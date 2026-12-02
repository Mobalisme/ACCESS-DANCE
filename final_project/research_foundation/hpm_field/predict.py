"""Infer eight joints from one 128x128 RGB person crop and a field checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from field import FieldPose, JOINTS


def predict(checkpoint, image):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["joint_order"] != JOINTS:
        raise ValueError("Checkpoint joint names do not match")
    model = FieldPose(saved["kind"])
    model.load_state_dict(saved["state"])
    model.eval()
    with Image.open(image) as im:
        if im.size != (128, 128):
            raise ValueError("Expected a 128x128 person crop as produced by the study manifest")
        rgb = torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)[None].float() / 255
    with torch.inference_mode():
        xy = (model(rgb)[0][0] + 1) * 63.5
    return dict(model=saved["kind"], coordinate_system="crop pixels, x right, y down",
                joints={j: p for j, p in zip(JOINTS, xy.tolist(), strict=True)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(json.dumps(predict(args.checkpoint, args.image), indent=2))
