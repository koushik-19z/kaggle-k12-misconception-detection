"""One or more time-boxed inference cycles: push kernel -> wait -> fetch output -> merge cache CSVs into the private dataset -> new version.

Usage: python cycle_infer.py <kernel_dir> <out_dir> <dataset_dir> <n_cycles> [cache_names=reader_test.csv]
Stops early when a run exceeds 13 minutes (the user's 10-12 min cap) or when the kernel reports nothing left to do.
"""
import json, os, subprocess, sys, time, pathlib
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kaggle_run import push, wait, fetch, sh

kdir, out, ddir, n = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
names = sys.argv[5].split(",") if len(sys.argv) > 5 else ["reader_test.csv"]
for cycle in range(n):
    t0 = time.time(); ref = push(kdir); time.sleep(45)
    st = wait(ref, 30); minutes = (time.time() - t0) / 60
    fetch(ref, str(out))
    print(f"=== cycle {cycle + 1}/{n}: {st} in {minutes:.1f} min (incl. queue)", flush=True)
    done_total = None
    for name in names:
        src = out / name
        if src.exists():
            new = pd.read_csv(src); dst = ddir / name
            if dst.exists():
                old = pd.read_csv(dst); merged = pd.concat([old, new]).drop_duplicates("trace_id", keep="last")
            else:
                merged = new
            merged.to_csv(dst, index=False); done_total = len(merged)
            print(f"  {name}: run has {len(new)} rows -> dataset {len(merged)} rows", flush=True)
    r = subprocess.run(["kaggle", "datasets", "version", "-p", str(ddir), "-m", f"cycle {cycle + 1}: {done_total} rows", "--dir-mode", "skip"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("  dataset:", (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "?", flush=True)
    log = (out / f"{ref.split('/')[-1]}.txt")
    txt = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    if "nothing to do" in txt or (done_total is not None and done_total >= 3498):
        print("all rows transcribed", flush=True); break
    if st != "COMPLETE":
        print("run did not complete; stopping the loop", flush=True); break
    if minutes > 13.5:
        print("run exceeded the time cap; stopping the loop for review", flush=True); break
    time.sleep(90)  # let the new dataset version become available before the next push
