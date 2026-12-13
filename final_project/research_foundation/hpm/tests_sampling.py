"""E-V10 equivalence + benchmark: batched sampling vs the legacy repeat_interleave path.
Tolerances fixed BEFORE running: forward max|diff| <= 1e-5, gradient max|diff| <= 1e-4 (float32).
  python -m hpm.tests_sampling            (CPU)
  python -m hpm.tests_sampling --device cuda --batch 32
"""
import argparse, time
import torch
from .ops import SampledOp, SQ9_F, HEX_UNIT7

FWD_TOL, GRAD_TOL = 1e-5, 1e-4


def check(op, f):
    outs, grads = [], []
    for legacy in (True, False):
        op.legacy = legacy
        x = f.clone().requires_grad_(True)
        op.zero_grad()
        y = op(x)
        (y * torch.linspace(-1, 1, y.numel(), device=y.device).reshape(y.shape)).sum().backward()
        outs.append(y.detach()); grads.append([x.grad.detach()] + [p.grad.detach().clone() for p in op.parameters() if p.grad is not None])
    fwd = (outs[0] - outs[1]).abs().max().item()
    grd = max((a - b).abs().max().item() for a, b in zip(grads[0], grads[1]))
    return fwd, grd


def bench(op, f, legacy, reps, device):
    op.legacy = legacy
    with torch.no_grad():
        for _ in range(5):
            op(f)                                       # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(reps):
            op(f)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / reps
        mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    return ms, mem


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu"); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(0)
    f = torch.randn(a.batch, 40, 32, 32, device=dev)
    ok = True
    for name, op in [("F free sq9", SampledOp(40, SQ9_F, "free")), ("FD free+diff", SampledOp(40, SQ9_F, "free", diff=True)),
                     ("DH affine hex7", SampledOp(40, HEX_UNIT7, "affine")), ("DHD affine+diff", SampledOp(40, HEX_UNIT7, "affine", diff=True))]:
        op = op.to(dev)
        if hasattr(op, "off"):                           # non-zero offsets so the test is not trivial
            torch.nn.init.normal_(op.off.weight, std=0.05)
        fwd, grd = check(op, f)
        good = fwd <= FWD_TOL and grd <= GRAD_TOL
        ok &= good
        t_old, m_old = bench(op, f, True, a.reps, dev)
        t_new, m_new = bench(op, f, False, a.reps, dev)
        print(f"{name:16s} fwd {fwd:.1e} grad {grd:.1e} {'PASS' if good else 'FAIL'} | legacy {t_old:.2f} ms"
              + (f" {m_old:.0f} MB" if m_old else "") + f" -> batched {t_new:.2f} ms" + (f" {m_new:.0f} MB" if m_new else ""))
    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)      # 2026-12-11: a failed check must not finish with rc=0 (E-V10 did)
