"""Sequential experiment queue for the PC GPU (E-V10..V13).  Track B automation.

  python -B run_queue.py queues/tonight_20261209.json            run every step not yet done
  python -B run_queue.py queues/tonight_20261209.json --only v11  run named steps only
  python -B run_queue.py queues/tonight_20261209.json --dry       show what would run

Each step: {"name", "cmd": [...], "cwd": "relative to this folder", "done_if": "path that exists when the
step finished", "minutes": rough estimate}.  "{py}" in cmd is replaced by this Python.
- A step whose done_if exists is skipped (no re-download, no re-training); delete it to rerun.
- Output of every step goes to work/queue_logs/<name>.log; status lines to work/queue_log.jsonl
  (start, end, seconds, return code, skipped).  A failing step is recorded and the queue continues,
  unless the step says "stop_on_error": true.  A failed or skipped step is never reported as done.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("--only", nargs="*"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    steps = json.loads(Path(a.config).read_text(encoding="utf-8"))["steps"]
    logs = HERE / "work" / "queue_logs"; logs.mkdir(parents=True, exist_ok=True)
    status = HERE / "work" / "queue_log.jsonl"
    env = dict(os.environ, PYTHONUTF8="1")
    env["Path"] = str(Path(sys.executable).parent / "Library" / "bin") + os.pathsep + env.get("Path", env.get("PATH", ""))
    total = sum(s.get("minutes", 0) for s in steps if not a.only or s["name"] in a.only)
    print(f"{len(steps)} steps, about {total} min if nothing is done yet", flush=True)
    for s in steps:
        if a.only and s["name"] not in a.only:
            continue
        cwd = (HERE / s.get("cwd", ".")).resolve()
        done = s.get("done_if")
        rec = dict(name=s["name"], cmd=s["cmd"], cwd=str(cwd))
        if done and (cwd / done).exists():
            print(f"[skip] {s['name']}: {done} exists", flush=True)
            rec.update(skipped=True, at=time.strftime("%Y-%m-%d %H:%M:%S"))
        elif a.dry:
            print(f"[would run ~{s.get('minutes', '?')} min] {s['name']}: {' '.join(s['cmd'])}", flush=True)
            continue
        else:
            cmd = [c.replace("{py}", sys.executable) for c in s["cmd"]]
            print(f"[run] {s['name']} (~{s.get('minutes', '?')} min) -> {logs / (s['name'] + '.log')}", flush=True)
            t0 = time.time()
            with open(logs / f"{s['name']}.log", "a", encoding="utf-8") as log:
                log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n"); log.flush()
                proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace")
                for line in proc.stdout:
                    sys.stdout.write("    " + line); log.write(line); log.flush()
                rc = proc.wait()
            ok = rc == 0 and (not done or (cwd / done).exists())
            rec.update(skipped=False, rc=rc, ok=ok, seconds=round(time.time() - t0),
                       at=time.strftime("%Y-%m-%d %H:%M:%S"))
            print(f"[{'done' if ok else 'FAILED'}] {s['name']} rc={rc} {rec['seconds']}s", flush=True)
            if not ok and s.get("stop_on_error"):
                with status.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sys.exit(f"stopped at {s['name']}")
        with status.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
