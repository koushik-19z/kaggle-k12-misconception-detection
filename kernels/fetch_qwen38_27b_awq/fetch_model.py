# CPU kernel, internet ON: mirror an open-weight quantized model from the Hugging Face Hub into /kaggle/working so that later
# notebooks can attach this kernel's output as an input and run with internet OFF (reproducibility requirement).
# Default: avyukth/Qwen3.8-27B-AWQ-INT4 (W4A16 g128 compressed-tensors, ~17.7 GiB; vision tower + lm_head kept bf16).
import os, time, json, sys, subprocess

REPO = os.environ.get("HF_REPO", "avyukth/Qwen3.8-27B-AWQ-INT4")
DEST = "/kaggle/working/" + REPO.split("/")[-1].lower()
t0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub[hf_transfer]"], check=False)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download, HfApi
info = HfApi().model_info(REPO, files_metadata=True)
total = sum((s.size or 0) for s in info.siblings) / 1e9
print(f"{REPO}: {len(info.siblings)} files, {total:.1f} GB", flush=True)
for s in info.siblings:
    print("  ", s.rfilename, round((s.size or 0) / 1e6, 1), "MB")
path = snapshot_download(REPO, local_dir=DEST, max_workers=8)
got = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(DEST) for f in fs) / 1e9
print(f"downloaded to {path}: {got:.1f} GB in {time.time() - t0:.0f}s", flush=True)
cfg = json.load(open(os.path.join(DEST, "config.json")))
print("model_type:", cfg.get("model_type"), "| architectures:", cfg.get("architectures"), "| quant:", json.dumps(cfg.get("quantization_config", {}))[:600])
json.dump({"repo": REPO, "gb": got, "seconds": time.time() - t0}, open("/kaggle/working/fetch_summary.json", "w"))
