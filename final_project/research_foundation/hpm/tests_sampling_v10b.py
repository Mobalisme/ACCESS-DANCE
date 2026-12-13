"""E-V10b: diagnosis of the E-V10 GPU gradient FAIL (post-hoc; E-V10 itself stays FAIL under its
pre-registered absolute tolerance grad <= 1e-4).  Updated 2026-12-11 before its first run.

What is compared (same weights, same input, same loss for every run):
  REF          CPU float64, legacy path (repeat_interleave)         - high-precision reference
  CPU64 new    CPU float64, batched path                             - is the CHANGE exact? (rounding removed)
  CPU32 old/new  CPU float32, legacy / batched
  GPU32 old/new  GPU float32, legacy / batched, each run --repeats times (CUDA grid_sample backward uses
                 atomicAdd, so repeated runs may differ: PyTorch documents it as non-deterministic)
For every gradient tensor (input, offset conv, weights ...) and every run:
  abs = max |g_run - g_REF|        rel = abs / max |g_REF|
  spread = max |g_run_i - g_run_j| over the repeats of one configuration (non-determinism)
Reading rule (fixed before running):
  1. the change is EXACT if CPU64 new vs REF has rel <= 1e-9 for every tensor;
  2. in float32 the batched path is EQUIVALENT if, for every tensor, its error vs REF is at most
     max(2 x legacy error vs REF, 1e-6 relative) on the same device (i.e. no worse than the old code);
  3. otherwise NOT EQUIVALENT -> keep the legacy path (--legacy-sampling) for new training runs.
Exit code: 0 = equivalent, 1 = not equivalent (so run_queue.py marks the step FAILED), 2 = CUDA requested
but missing.  A JSON report is written with --out.
  python -m hpm.tests_sampling_v10b --device cuda --batch 32 --repeats 5 --out <file.json>
"""
import argparse, json, sys, time
import torch
from .ops import SampledOp, SQ9_F, HEX_UNIT7

OPS = [("F free sq9", lambda: SampledOp(40, SQ9_F, "free")),
       ("FD free+diff", lambda: SampledOp(40, SQ9_F, "free", diff=True)),
       ("DH affine hex7", lambda: SampledOp(40, HEX_UNIT7, "affine")),
       ("DHD affine+diff", lambda: SampledOp(40, HEX_UNIT7, "affine", diff=True))]


def grads(op, f, legacy):
    op.legacy = legacy
    x = f.clone().requires_grad_(True)
    op.zero_grad()
    y = op(x)
    w = torch.linspace(-1, 1, y.numel(), device=y.device, dtype=y.dtype).reshape(y.shape)
    (y * w).sum().backward()
    out = {"output": y.detach(), "input": x.grad.detach()}
    for n, p in op.named_parameters():
        if p.grad is not None:
            out[n] = p.grad.detach().clone()
    return {k: v.double().cpu() for k, v in out.items()}


def compare(a, ref):
    rows = {}
    for k in ref:
        scale = ref[k].abs().max().item() or 1.0
        d = (a[k] - ref[k]).abs().max().item()
        rows[k] = dict(abs=d, rel=d / scale, max_ref=scale)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu"); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=5); ap.add_argument("--out")
    a = ap.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available"); sys.exit(2)
    configs = [("CPU64", "cpu", torch.float64), ("CPU32", "cpu", torch.float32)]
    if a.device.startswith("cuda"):
        configs.append(("GPU32", a.device, torch.float32))
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, batch=a.batch, repeats=a.repeats,
               gpu=torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
               deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
               cudnn_deterministic=torch.backends.cudnn.deterministic)
    print(json.dumps(env))
    report, verdict_exact, verdict_eq = dict(env=env, ops={}), True, True
    torch.manual_seed(0)
    f64 = torch.randn(a.batch, 40, 32, 32, dtype=torch.float64)
    for name, mk in OPS:
        torch.manual_seed(1)
        base = mk().double()
        if hasattr(base, "off"):
            torch.nn.init.normal_(base.off.weight, std=0.05)           # non-zero offsets: non-trivial sampling
        state = {k: v.clone() for k, v in base.state_dict().items()}
        ref = grads(base, f64, True)
        res = {}
        for cname, dev, dt in configs:
            op = mk().to(dev, dt); op.load_state_dict({k: v.to(dev, dt) if v.is_floating_point() else v.to(dev) for k, v in state.items()})
            f = f64.to(dev, dt)
            for legacy in (True, False):
                runs, times = [], []
                for _ in range(a.repeats if dev != "cpu" else (1 if dt == torch.float64 else 2)):
                    t0 = time.perf_counter(); runs.append(grads(op, f, legacy)); times.append(time.perf_counter() - t0)
                err = [compare(r, ref) for r in runs]
                spread = {k: max((runs[i][k] - runs[j][k]).abs().max().item()
                                 for i in range(len(runs)) for j in range(i + 1, len(runs))) if len(runs) > 1 else 0.0
                          for k in ref}
                res[f"{cname} {'old' if legacy else 'new'}"] = dict(
                    worst={k: dict(abs=max(e[k]["abs"] for e in err), rel=max(e[k]["rel"] for e in err)) for k in ref},
                    spread=spread, n_runs=len(runs), seconds=round(sum(times), 3))
        # verdicts
        exact = all(v["rel"] <= 1e-9 for v in res["CPU64 new"]["worst"].values())
        eq = {}
        for cname, _, dt in configs:
            if dt == torch.float64:
                continue
            old, new = res[f"{cname} old"]["worst"], res[f"{cname} new"]["worst"]
            eq[cname] = all(new[k]["rel"] <= max(2 * old[k]["rel"], 1e-6) for k in ref)
        verdict_exact &= exact; verdict_eq &= all(eq.values())
        report["ops"][name] = dict(results=res, change_exact_fp64=exact, equivalent_fp32=eq)
        print(f"\n== {name}: change exact in float64: {exact} | float32 equivalent: {eq}")
        keys = list(ref)
        print(f"   {'tensor':20s} {'max|ref|':>9s} " + " ".join(f"{c:>22s}" for c in res))
        for k in keys:
            print(f"   {k:20s} {ref[k].abs().max().item():9.2e} " +
                  " ".join(f"{res[c]['worst'][k]['abs']:9.1e}/{res[c]['worst'][k]['rel']:8.1e}"
                           + ("*" if res[c]['spread'][k] > 0 else " ") for c in res))
        print("   (abs/rel error vs CPU float64 legacy; * = repeated runs of that config differed)")
        for c in res:
            sp = max(res[c]["spread"].values())
            if sp > 0:
                print(f"   run-to-run spread {c}: max {sp:.1e}")
    ok = verdict_exact and verdict_eq
    report["verdict"] = dict(change_exact_fp64=verdict_exact, equivalent_fp32=verdict_eq, ok=ok)
    print("\nEQUIVALENT: batched path is exact in float64 and no less accurate than the legacy path in float32"
          if ok else "\nNOT EQUIVALENT - keep --legacy-sampling for new runs; inspect the rows above")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
