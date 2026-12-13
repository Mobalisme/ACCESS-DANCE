"""E-V18: controlled re-measurement of HPM-Pose inference speed (follow-up of the FD seed 418 outlier).

Background (kept, not deleted): in E-V11 FD seed 418 logged 0.446 ms/crop vs 0.149 / 0.134 for seeds
416 / 417, and the same run also trained slower (176.7 s vs ~110 s) and its synchronised batch-32 timing
was 11.3 ms vs ~3.35 ms.  Cause unknown.  The logged 'ms/crop' came from candidates() (wall clock over the
whole dev set, host->device copies included, no warm-up), so it is not a pure model time.

This script measures every requested model the same way, in interleaved rounds (A B C, A B C, ...), so a
slow period on the GPU shows up as a slow ROUND for all models, while a slow MODEL is slow in every round.
Per model x batch size: warm-up, synchronised per-iteration timing, mean / median / p95 / max, peak memory,
ms per crop (= batch time / batch size).  'frame' timing (crop extraction + model + decode for P people)
is measured separately by multi_person_bench.py.
Optional --old-style <data dir>: repeat the original candidates() loop on the COCO dev holdout, so the new
numbers can be put next to the logged ones (same function, same data).

  python -B bench_speed.py work/bench_20261211 --ckpt work/opstudy_20261209_v11/ckpt --models FD_seed416 FD_seed417 FD_seed418 F_seed418 --batches 1 8 32 --rounds 3
  python -B bench_speed.py work/bench_cpu_smoke --models FD F --device cpu --reps 5 --warmup 2      (random weights)
"""
import argparse, json, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hpm.timing import stats, gpu_snapshot, contended, timed  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("ros", HERE / "rgb_operator_study.py")
ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)


def load(name, ckpt_dir, device):
    """'FD_seed418' -> OperatorNet('FD') with <ckpt_dir>/FD_seed418/final.pt; 'FD' -> random init."""
    kind = name.split("_seed")[0]
    net = ros.OperatorNet(kind)
    src = "random-init"
    if ckpt_dir and "_seed" in name:
        p = Path(ckpt_dir) / name / "final.pt"
        net.load_state_dict(torch.load(p, map_location="cpu"))
        src = str(p)
    return net.to(device).eval(), src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--ckpt"); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32]); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--old-style", help="data dir for the candidates() loop")
    a = ap.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA requested but not available")
    device = torch.device(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)          # never overwrite an earlier bench
    torch.backends.cudnn.benchmark = False
    nets = {m: load(m, a.ckpt, device) for m in a.models}
    rows = None
    if a.old_style:
        from pose_data import ROOT  # noqa: F401  (path setup as in rgb_operator_study)
        sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
        from train_square import public_set
        rows = public_set(Path(a.old_style) / "val2017/joints.csv", "test")
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, device=str(device),
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
               cudnn_benchmark=False, warmup=a.warmup, reps=a.reps, rounds=a.rounds, batches=a.batches,
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(env), flush=True)
    results = []
    for rnd in range(a.rounds):
        for name, (net, src) in nets.items():
            for b in a.batches:
                x = torch.zeros(b, 3, 128, 128, device=device)
                before = gpu_snapshot()
                with torch.no_grad():
                    ms, peak = timed(lambda: net(x, 0.), device, a.warmup, a.reps)
                after = gpu_snapshot()
                s = stats(ms)
                rec = dict(round=rnd, model=name, weights=src, batch=b, ms_per_batch=s,
                           ms_per_crop_median=round(s["median"] / b, 4), peak_mem_mb=peak,
                           contended=contended(before, after), gpu_before=before, gpu_after=after)
                results.append(rec)
                print(f"round {rnd} {name:12s} batch {b:3d}  median {s['median']:.3f} ms  mean {s['mean']:.3f}  "
                      f"p95 {s['p95']:.3f}  max {s['max']:.3f}  -> {rec['ms_per_crop_median']:.4f} ms/crop  "
                      f"peak {peak} MB  contended {rec['contended']}", flush=True)
            if rows is not None:
                old = [ros.candidates(net, rows, device)[1] for _ in range(5)]
                results.append(dict(round=rnd, model=name, old_style_ms_per_crop=stats(old), n_crops=len(rows)))
                print(f"round {rnd} {name:12s} old-style candidates() loop: {stats(old)}", flush=True)
            (out / "bench_speed.json").write_text(json.dumps(dict(env=env, results=results), indent=1))
    # summary: per model x batch, median over rounds and the spread between rounds
    print("\nsummary (median ms per batch, each round):")
    for name in nets:
        for b in a.batches:
            r = [x["ms_per_batch"]["median"] for x in results if x.get("model") == name and x.get("batch") == b]
            print(f"  {name:12s} batch {b:3d}: " + "  ".join(f"{v:.3f}" for v in r)
                  + f"   ratio max/min {max(r) / min(r):.2f}")


if __name__ == "__main__":
    main()
