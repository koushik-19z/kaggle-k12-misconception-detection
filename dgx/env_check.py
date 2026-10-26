"""First 2 minutes on the DGX: torch/CUDA sanity, bf16 GEMM rate, memory, package versions."""
import time, sys
import torch

print("python", sys.version.split()[0], "| torch", torch.__version__, "| cuda", torch.version.cuda, "| available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0), "| mem GB", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16); b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        c = a @ b
    torch.cuda.synchronize(); dt = (time.time() - t) / 10
    print(f"bf16 GEMM 8192^3: {2 * 8192 ** 3 / dt / 1e12:.0f} TFLOP/s (DGX Spark GB10: expect roughly 100; H100: 600+)")
for mod in ["transformers", "peft", "accelerate", "pandas", "sklearn", "scipy", "PIL"]:
    try:
        m = __import__(mod); print(mod, getattr(m, "__version__", "?"))
    except Exception as e:
        print(mod, "MISSING", e)
try:
    import vllm; print("vllm", vllm.__version__)
except Exception as e:
    print("vllm MISSING (reader_infer.py falls back to HF generate, ~10x slower):", str(e)[:120])
