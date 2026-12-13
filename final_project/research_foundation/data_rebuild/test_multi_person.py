"""Checks for hpm/multi_person.py (CPU, no data needed, ~10 s):
  1. GPU-style batch crops == the training crops of train_square.public_set (cv2.warpAffine), incl. boxes
     that leave the frame;
  2. track linkage: batch output for each track id == single-person inference on that person, whatever the
     order of the box dict and whatever ids are used; no row is ever returned under another id.
  python -B test_multi_person.py
"""
import random, sys
from pathlib import Path
import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpm.multi_person import HPMMultiPerson, crop_params, batch_crops  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("ros", Path(__file__).with_name("rgb_operator_study.py"))
ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)


def cv2_crop(rgb, box):
    x0, y0, s = crop_params(box)
    T = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(rgb, T, (128, 128), flags=cv2.INTER_LINEAR)


def main():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    rgb = cv2.GaussianBlur(rgb, (0, 0), 2)          # smooth image: interpolation differences stay small
    boxes = {7: (100, 50, 60, 150), 3: (300.5, 80.2, 80, 200), 11: (-20, 200, 70, 190), 5: (600, 10, 90, 120)}
    frame = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    ids = sorted(boxes)
    crops = batch_crops(frame, [crop_params(boxes[i]) for i in ids]).permute(0, 2, 3, 1).numpy() * 255
    worst = 0.0
    for k, i in enumerate(ids):
        ref = cv2_crop(rgb, boxes[i]).astype(np.float32)
        d = np.abs(crops[k] - ref)
        # cv2 uses 5-bit fixed-point interpolation weights; inside-frame pixels must agree to a few grey levels
        worst = max(worst, float(np.percentile(d, 99)))
    print(f"crop vs cv2.warpAffine: 99th percentile |diff| {worst:.2f} grey levels (of 255)")
    assert worst <= 4.0

    torch.manual_seed(0)
    net = ros.OperatorNet("FD")
    for p in net.parameters():                      # random but non-trivial weights
        torch.nn.init.normal_(p, std=0.05)
    mp = HPMMultiPerson(net, "cpu")
    full = mp.infer(rgb, boxes)
    for i in ids:                                    # single-person reference
        one = mp.infer(rgb, {i: boxes[i]})[i]
        assert np.allclose(one["joints"], full[i]["joints"], atol=1e-3), i
        assert np.allclose(one["score"], full[i]["score"], atol=1e-5), i
    for trial in range(5):                           # shuffled dict order and renamed ids
        keys = list(boxes); random.Random(trial).shuffle(keys)
        rename = {k: f"P{100 - n:02d}" for n, k in enumerate(keys)}
        res = mp.infer(rgb, {rename[k]: boxes[k] for k in keys})
        for k in keys:
            assert np.allclose(res[rename[k]]["joints"], full[k]["joints"], atol=1e-3)
    # every joint of a person must lie in (or near) that person's crop window, never in another one's
    for i in ids:
        x0, y0, s = crop_params(boxes[i])
        j = full[i]["joints"]
        assert ((j >= [x0 - 1, y0 - 1]) & (j <= [x0 + 128 / s + 1, y0 + 128 / s + 1])).all()
    print("track linkage: batch == single-person for every id, order/rename invariant: PASS")
    print("ALL PASS (multi_person)")


if __name__ == "__main__":
    main()
