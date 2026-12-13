"""STATUS 2026-12-11: PRESERVED, OUT OF SCOPE (group work removed from the project; not queued).
G-V05: HPM-Pose multi-person batch inference - speed and accuracy vs number of people (1, 2, 3, 5, 7).

Frame pipeline timed end to end (synchronised): upload frame -> P crops on the GPU (one grid_sample) ->
ONE batched forward -> decode to frame pixels per track id.  Also timed: the same P people with one forward
per person ('loop'), to show what batching buys.  Per P: mean / median / p95 / max ms per frame, FPS
(= 1000 / mean), per-stage ms, peak GPU memory.

Accuracy (needs --data and --ckpt): COMPOSITE frames.  P single-person dev crops (COCO val dev 64 + UIW dev)
are pasted at random, non-overlapping places on a 1280x720 canvas (each crop resized to 160 px); every
person gets a random track id and the box dict is shuffled.  PCK@0.05 / 0.1 of the HPM output (frame px,
normalised by the person's crop side / 1.25, as in rgb_operator_study.crop_metrics) and the count of joints
returned under a wrong id.  These are NOT real group scenes (no occlusion, no real crowd): real group
accuracy needs PoseTrack / DanceTrack (G-V03/V04) and stays open.  val1000 is never used here.

  python -B multi_person_bench.py work/mp_bench_20261211 --ckpt work/opstudy_20261209_v13b/ckpt/FD_seed416/final.pt --kind FD --data work/pose_coco5000
  python -B multi_person_bench.py work/mp_smoke --kind FD --device cpu --reps 5 --warmup 1      (random weights, speed only)
"""
import argparse, json, random, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hpm.multi_person import HPMMultiPerson, crop_params  # noqa: E402
from hpm.timing import stats, gpu_snapshot, contended  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("ros", HERE / "rgb_operator_study.py")
ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)
CANVAS_W, CANVAS_H, SIDE = 1280, 720, 160


def composite(rows, P, rng):
    """P dev crops on one canvas -> (rgb, {tid: box}, {tid: truth (8,2) frame px}, {tid: norm px})."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 40, np.uint8)
    cells = [(cx, cy) for cy in range(0, CANVAS_H - SIDE + 1, SIDE) for cx in range(0, CANVAS_W - SIDE + 1, SIDE)]
    rng.shuffle(cells)
    boxes, truth, norm = {}, {}, {}
    for k in range(P):
        r = rows[rng.integers(len(rows))]
        cx, cy = cells[k]
        cx += int(rng.integers(0, 12)); cy += int(rng.integers(0, 12))
        cx, cy = min(cx, CANVAS_W - SIDE), min(cy, CANVAS_H - SIDE)
        canvas[cy:cy + SIDE, cx:cx + SIDE] = cv2.resize(r[0], (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        f = SIDE / 128
        inner = SIDE / 1.25                                       # the original box is the central 1/1.25 square
        tid = f"P{rng.integers(1, 99):02d}_{k}"
        boxes[tid] = (cx + (SIDE - inner) / 2, cy + (SIDE - inner) / 2, inner, inner)
        truth[tid] = r[1] * f + [cx, cy]
        norm[tid] = inner
    keys = list(boxes); rng.shuffle(keys)
    return canvas, {k: boxes[k] for k in keys}, truth, norm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--ckpt"); ap.add_argument("--kind", default="FD")
    ap.add_argument("--data"); ap.add_argument("--people", type=int, nargs="+", default=[1, 2, 3, 5, 7])
    ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--frames", type=int, default=200, help="composite frames per P for accuracy")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA requested but not available")
    device = torch.device(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    net = ros.OperatorNet(a.kind)
    if a.ckpt:
        net.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    mp = HPMMultiPerson(net, device)
    rows = []
    if a.data:
        from pose_data import ROOT
        sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
        from train_square import public_set
        d = Path(a.data)
        rows = public_set(d / "val2017/joints.csv", "test")
        if (d / "uiw/joints.csv").is_file():
            rows += public_set(d / "uiw/joints.csv", "test")
    env = dict(torch=torch.__version__, device=str(device), kind=a.kind, ckpt=a.ckpt or "random-init",
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None, canvas=[CANVAS_W, CANVAS_H],
               warmup=a.warmup, reps=a.reps, accuracy="composite dev frames" if rows else "not measured (no --data/--ckpt)")
    print(json.dumps(env), flush=True)
    res = []
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    for P in a.people:
        rng = np.random.default_rng(P)
        if rows:
            canvas, boxes, _, _ = composite(rows, P, rng)
        else:                                                     # speed only: textured noise, P boxes on a grid
            canvas = cv2.GaussianBlur(rng.integers(0, 256, (CANVAS_H, CANVAS_W, 3), dtype=np.uint8), (0, 0), 3)
            boxes = {f"P{k + 1:02d}": (40 + 170 * k % 1100, 60 + 300 * (k // 7), 110, 260) for k in range(P)}
        rec = dict(people=P)
        for mode in ("batched", "loop"):
            def run():
                if mode == "batched":
                    mp.infer(canvas, boxes)
                else:
                    for tid, b in boxes.items():
                        mp.infer(canvas, {tid: b})
            for _ in range(a.warmup):
                run()
            if device.type == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            before, ms, stage = gpu_snapshot(), [], {}
            for _ in range(a.reps):
                t0 = time.perf_counter()
                if mode == "batched":
                    mp.infer(canvas, boxes, stage)
                else:
                    run()
                sync(); ms.append((time.perf_counter() - t0) * 1000)
            after = gpu_snapshot()
            s = stats(ms)
            rec[mode] = dict(ms_per_frame=s, fps=round(1000 / s["mean"], 1),
                             peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None,
                             contended=contended(before, after),
                             stages_ms_mean={k: round(v / a.reps, 4) for k, v in stage.items()} if stage else None)
        if rows and a.ckpt:
            e, wrong = [], 0
            for _ in range(a.frames):
                canvas, boxes, truth, norm = composite(rows, P, rng)
                outp = mp.infer(canvas, boxes)
                assert set(outp) == set(boxes)
                for tid, o in outp.items():
                    t = truth[tid]
                    ok = np.isfinite(t).all(-1)
                    e += list(np.linalg.norm(o["joints"][ok] - t[ok], axis=-1) / norm[tid])
                    # a joint 'belongs to another id' if it is nearer to another person's truth than to its own
                    for j in np.where(ok)[0]:
                        d_own = np.linalg.norm(o["joints"][j] - t[j])
                        d_other = min((np.linalg.norm(o["joints"][j] - truth[u][j]) for u in truth
                                       if u != tid and np.isfinite(truth[u][j]).all()), default=np.inf)
                        wrong += int(d_other < d_own)
            e = np.array(e)
            rec["accuracy"] = dict(pck005=round(float((e <= .05).mean()), 4), pck01=round(float((e <= .1).mean()), 4),
                                   joints=int(e.size), joints_nearer_another_person=wrong, frames=a.frames)
        res.append(rec)
        b, l = rec["batched"], rec["loop"]
        print(f"P={P}: batched median {b['ms_per_frame']['median']:.2f} ms p95 {b['ms_per_frame']['p95']:.2f} "
              f"({b['fps']} FPS, peak {b['peak_mem_mb']} MB, stages {b['stages_ms_mean']}) | loop median "
              f"{l['ms_per_frame']['median']:.2f} ms ({l['fps']} FPS)" + (f" | acc {rec['accuracy']}" if 'accuracy' in rec else ""),
              flush=True)
        (out / "multi_person_bench.json").write_text(json.dumps(dict(env=env, results=res), indent=1))


if __name__ == "__main__":
    main()
