import subprocess, sys, json, time
t0 = time.time()
print("=== GPU probe ===", flush=True)
out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"], capture_output=True, text=True)
print(out.stdout, flush=True)
try:
    import torch
    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(), "| n:", torch.cuda.device_count(), flush=True)
except Exception as e:
    print("torch import failed:", e, flush=True)
print("internet check:", flush=True)
out = subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-d", "/tmp/pipprobe", "-q", "tabulate"], capture_output=True, text=True)
print("pip download rc:", out.returncode, out.stderr[-200:] if out.returncode else "ok", flush=True)
import shutil
tu = shutil.disk_usage("/kaggle/working")
print(f"disk working: {tu.free/1e9:.1f} GB free / {tu.total/1e9:.1f} GB", flush=True)
# list competition data dirs to confirm layout
import glob, os
for pat in ["/kaggle/input/**/train.csv", "/kaggle/input/**/images"]:
    hits = glob.glob(pat, recursive=True)[:5]
    print(pat, "->", hits, flush=True)
d = os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
for sub in sorted(os.listdir(d)):
    p = os.path.join(d, sub)
    if os.path.isdir(p):
        subs = os.listdir(p)[:5]
        print("DIR", sub, len(os.listdir(p)), subs, flush=True)
    else:
        print("FILE", sub, os.path.getsize(p), flush=True)
print("done in", round(time.time()-t0), "s", flush=True)
