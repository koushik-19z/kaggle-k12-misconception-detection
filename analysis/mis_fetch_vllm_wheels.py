# CPU kernel, internet ON: download the vLLM wheel set (for the Kaggle image's torch/CUDA 13 stack) into /kaggle/working/wheels
# so that the final inference notebook can `pip install --no-index --find-links wheels vllm==0.31.0` with internet OFF.
# Also records the exact environment (pip freeze) for reproducibility.
import subprocess, sys, os, time, json, platform

t0 = time.time()
os.makedirs("/kaggle/working/wheels", exist_ok=True)
VLLM = "vllm==0.31.0"
print(platform.python_version(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=open("/kaggle/working/pip_freeze_base.txt", "w"))
# download the full dependency closure as wheels (binary only; resolves against the current environment's python)
r = subprocess.run([sys.executable, "-m", "pip", "download", VLLM, "-d", "/kaggle/working/wheels", "--only-binary=:all:",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu130"], capture_output=True, text=True)
print(r.stdout[-4000:], r.stderr[-4000:], flush=True)
files = sorted(os.listdir("/kaggle/working/wheels"))
total = sum(os.path.getsize(f"/kaggle/working/wheels/{f}") for f in files) / 1e9
print(f"{len(files)} wheels, {total:.2f} GB, {time.time() - t0:.0f}s", flush=True)
for f in files:
    print(" ", f, round(os.path.getsize(f"/kaggle/working/wheels/{f}") / 1e6, 1), "MB")
# verify an offline install works in a venv-free way: dry run resolution against the folder
r = subprocess.run([sys.executable, "-m", "pip", "install", "--dry-run", "--no-index", "--find-links", "/kaggle/working/wheels", VLLM],
                   capture_output=True, text=True)
print("DRY-RUN offline install rc=", r.returncode, r.stdout[-1500:], r.stderr[-1500:], flush=True)
json.dump({"vllm": VLLM, "n_wheels": len(files), "gb": total, "dry_run_rc": r.returncode}, open("/kaggle/working/wheels_summary.json", "w"))
