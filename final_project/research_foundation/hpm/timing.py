"""Controlled timing helpers shared by the speed and multi-person benchmarks (E-V18, G-V02/G-V05).

Protocol (same for every number we report from now on):
  - warm-up iterations first (cuDNN / allocator / kernel selection), not timed;
  - every timed iteration is closed with torch.cuda.synchronize(), so GPU work is inside the interval;
  - report n, mean, median, p95, min, max (ms) and peak allocated GPU memory (reset before the timed loop);
  - nvidia-smi is read before and after: other compute processes, utilisation, SM clock, temperature,
    power state.  A run with another process on the GPU is flagged 'contended', not discarded.
"""
import os, shutil, subprocess, time
import numpy as np


def stats(ms):
    a = np.asarray(ms, dtype=float)
    return dict(n=int(a.size), mean=round(float(a.mean()), 4), median=round(float(np.median(a)), 4),
                p95=round(float(np.percentile(a, 95)), 4), min=round(float(a.min()), 4), max=round(float(a.max()), 4))


def gpu_snapshot():
    """nvidia-smi state; None fields if nvidia-smi is not available."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return dict(available=False)
    q = "name,utilization.gpu,memory.used,memory.total,clocks.sm,clocks.max.sm,temperature.gpu,power.draw,pstate"
    try:
        g = subprocess.run([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10).stdout.strip().splitlines()
        apps = subprocess.run([exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception as e:                                         # noqa: BLE001
        return dict(available=False, error=str(e))
    gpus = [dict(zip(q.split(","), (v.strip() for v in line.split(",")))) for line in g]
    me = os.getpid()
    procs = []
    for line in apps:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            procs.append(dict(pid=int(parts[0]), name=parts[1], mem_mb=parts[2], self=int(parts[0]) == me))
    others = [p for p in procs if not p["self"]]
    # On Windows (WDDM) nvidia-smi often cannot list per-process usage; then utilisation before the run is the signal.
    return dict(available=True, at=time.strftime("%Y-%m-%d %H:%M:%S"), gpus=gpus, compute_apps=procs,
                other_compute_apps=len(others))


def contended(before, after, util_limit=10):
    """True/False/None: another process used the GPU around the measurement.
    On Windows (WDDM) nvidia-smi lists every program with a GPU context (explorer, browsers, Unity ...) as a
    'compute app', and the utilisation sample also contains this benchmark's own work, so neither can tell
    contention apart: return None (unknown) there and keep the raw snapshots for inspection.  (E-V18, 2026-12-11:
    63/63 runs were flagged True on Windows although utilisation before some runs was 0 %.)"""
    if not before.get("available") or os.name == "nt":
        return None
    if before.get("other_compute_apps") or after.get("other_compute_apps"):
        return True
    try:
        return float(before["gpus"][0]["utilization.gpu"]) > util_limit
    except (KeyError, ValueError, IndexError):
        return None


def timed(fn, device, warmup=20, reps=200):
    """Run fn() warmup + reps times; returns (list of ms, peak MB or None)."""
    import torch
    cuda = str(device).startswith("cuda")
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if cuda else None
    return ms, peak
