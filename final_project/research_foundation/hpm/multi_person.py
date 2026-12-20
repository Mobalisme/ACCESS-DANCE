"""HPM-Pose multi-person batch inference (HPM-Group G-V05).

STATUS 2026-12-11: PRESERVED, OUT OF SCOPE. Group dance / multi-person work was removed from the project
scope; this module is kept as written and tested (linkage test passes) but is not developed or queued.

One frame, P tracked people -> ONE forward pass of the HPM-Pose operator network on a (P, 3, 128, 128)
batch.  Each crop uses exactly the training convention of data_rebuild/train_square.public_set:
    side = 1.25 * max(box w, box h), square crop centred on the box, scale = 128 / side,
    crop pixel (u, v) <- frame pixel (u / scale + x0, v / scale + y0), bilinear, zeros outside
(train_square uses cv2.warpAffine; here the same mapping is done with grid_sample(align_corners=True) on the
device, so the frame is uploaded once and no crop is copied through the CPU).

Track linkage: the caller passes {track_id: box}.  The batch order is the sorted track ids, and every output
row is returned under its own track id, never by position, so a different detection order in the next frame
cannot swap joints between people (tested in tests_multi_person.py).

What this is and is not:
  - boxes and track ids come from the caller (MediaPipe Tasks + motion_core.group.MultiTracker in the Studio);
    HPM-Pose has no person detector of its own.
  - output: 8 upper-body joints (COCO 5..12: shoulders, elbows, wrists, hips) in frame pixels + a per-joint
    score (softmax peak of the site scores).  2D only.  It is kept SEPARATE from MediaPipe results.
"""
import time
import numpy as np
import torch
from torch.nn import functional as F

JOINTS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip")
CROP, PAD = 128, 1.25
FLIP = [1, 0, 3, 2, 5, 4, 7, 6]                     # left <-> right joint order (mirrored pass, E-V39)


def crop_params(box):
    """box (x, y, w, h) in frame px -> (x0, y0, scale) of the training crop convention."""
    x, y, w, h = (float(v) for v in box[:4])          # an optional 5th value (zoom unit, see infer) is not part of the box
    side = max(w, h) * PAD
    return x + (w - side) / 2, y + (h - side) / 2, CROP / side


def batch_crops(frame, params):
    """frame (3, H, W) float tensor on the device; params list of (x0, y0, scale) -> (P, 3, 128, 128)."""
    _, H, W = frame.shape
    p = torch.as_tensor(params, dtype=frame.dtype, device=frame.device)               # (P, 3)
    u = torch.arange(CROP, dtype=frame.dtype, device=frame.device)
    gx = (u[None, :] / p[:, 2:3] + p[:, 0:1]) / (W - 1) * 2 - 1                        # (P, 128) along x
    gy = (u[None, :] / p[:, 2:3] + p[:, 1:2]) / (H - 1) * 2 - 1                        # (P, 128) along y
    grid = torch.stack(torch.broadcast_tensors(gx[:, None, :], gy[:, :, None]), -1)   # (P, 128, 128, 2)
    return F.grid_sample(frame[None].expand(len(params), -1, -1, -1), grid, mode="bilinear",
                         padding_mode="zeros", align_corners=True)


class HPMMultiPerson:
    """Wraps a trained OperatorNet (rgb_operator_study.py).  net(x) -> (logits (B,8,S), sites (B,8,S,2)).
    2026-12-12: `net` may be a list of networks (same operator, different seeds).  With a `select` function their
    candidates are pooled (E-V30 candidate mode fusion); without one only the first network is used, as before."""

    def __init__(self, net, device, flip=False):
        """flip=True (E-V39): with a `select` function every network also sees the crop mirrored left-right; its
        candidates are mirrored back (x -> 128 - x, left/right joints swapped, as in ev26_cand_dump.both) and pooled."""
        self.flip = bool(flip)
        nets = list(net) if isinstance(net, (list, tuple)) else [net]
        self.nets = [n.to(device).eval() for n in nets]
        self.net = self.nets[0]
        self.device = torch.device(device)

    @torch.no_grad()
    def infer(self, frame_rgb, boxes, timings=None, select=None, t=None):
        """frame_rgb: (H, W, 3) uint8 numpy (RGB) or a (3, H, W) float tensor in [0, 1] already on the device.
        boxes: {track_id: (x, y, w, h)}.  Returns {track_id: {"joints": (8,2) frame px, "score": (8,),
        "box": box}}.  timings (dict, optional) receives upload / crop / model / decode milliseconds
        (synchronised on CUDA).  select: None = best site per joint; a function (cand, prob) -> positions (E-V26);
        or a stateful selector (hpm_select.LiveSelector) called with (cand, prob, crop params, ids, t)."""
        sync = (lambda: torch.cuda.synchronize(self.device)) if self.device.type == "cuda" else (lambda: None)
        t_frame = t                                                                      # time stamp of the frame (seconds), for stateful selection
        t = [time.perf_counter()]
        if isinstance(frame_rgb, np.ndarray):
            frame = torch.from_numpy(frame_rgb).to(self.device).permute(2, 0, 1).float() / 255
        else:
            frame = frame_rgb
        ids = sorted(boxes)
        if not ids:
            return {}
        sync(); t.append(time.perf_counter())
        params = [crop_params(boxes[i]) for i in ids]
        x = batch_crops(frame, params)
        sync(); t.append(time.perf_counter())
        outs = [n(x, 0.) for n in (self.nets if select is not None else self.nets[:1])]
        if self.flip and select is not None:                                             # E-V39 mirrored pass
            xf = x.flip(-1)
            for n in self.nets:
                lg, st = n(xf, 0.)
                st = st.clone(); st[..., 0] = CROP - st[..., 0]
                outs.append((lg[:, FLIP], st[:, FLIP]))
        logits, sites = outs[0]
        sync(); t.append(time.perf_counter())
        prob = logits.softmax(-1)
        if select is None:
            score, top = prob.max(-1)                                                    # (P, 8)
            pos = sites.gather(2, top[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)  # (P, 8, 2) crop px
            pos, score = pos.cpu().numpy(), score.cpu().numpy()
        else:                                                                            # E-V26: choose among the top-16 with body structure
            cs, ps = [], []
            for lg, st in outs:                                                          # several networks: pooled candidates
                pk, ik = lg.softmax(-1).topk(16, -1)
                cs.append(st.gather(2, ik[..., None].expand(-1, -1, -1, 2))); ps.append(pk / len(outs))
            cand = torch.cat(cs, 2).cpu().numpy()                                        # (P, 8, 16 * nets, 2)
            pk = torch.cat(ps, 2).cpu().numpy()
            if getattr(select, "stateful", False):                                       # E-V31: needs the crop transform, ids and time
                # a box may carry a 5th value: how many times larger the whole-body box is than this (zoomed) box,
                # so that body-relative limits keep their meaning when the crop shows only the upper body
                units = [float(boxes[i][4]) if len(boxes[i]) > 4 else 1.0 for i in ids]
                pos = select(cand, pk, params, ids, t_frame, units)
            else:
                pos = select(cand, pk)                                                   # (P, 8, 2) crop px
            hit = np.linalg.norm(cand - pos[:, :, None], axis=-1).argmin(-1)
            score = np.take_along_axis(pk, hit[..., None], -1)[..., 0] * len(outs)
        out = {}
        for k, tid in enumerate(ids):
            x0, y0, s = params[k]
            out[tid] = dict(joints=pos[k] / s + np.array([x0, y0], np.float32), score=score[k], box=tuple(boxes[tid][:4]))
        t.append(time.perf_counter())
        if timings is not None:
            for name, a, b in zip(("upload", "crop", "model", "decode"), t[:-1], t[1:]):
                timings[name] = timings.get(name, 0.0) + (b - a) * 1000
        return out


def boxes_from_keypoints(xy, valid, margin=0.08):
    """(17, 2) image keypoints (any detector) -> (x, y, w, h) box around the valid points, widened by
    `margin` of its size on each side.  Used to feed HPM from MediaPipe Tasks tracks."""
    p = xy[valid]
    if len(p) < 2:
        return None
    lo, hi = p.min(0), p.max(0)
    wh = np.maximum(hi - lo, 1.0)
    lo, hi = lo - margin * wh, hi + margin * wh
    return float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])
