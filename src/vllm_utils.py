"""vLLM helpers for Kaggle T4 x2: offline/online install, boot ladder, image loading, chunked cached generation with resume."""
from __future__ import annotations

import glob, importlib.util, json, math, os, re, subprocess, sys, time
import pandas as pd

VLLM_VERSION = "vllm==0.31.0"


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)


def gpu_info():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return out.strip().splitlines()


def ensure_vllm():
    """Install vLLM from an attached wheel folder if present (internet off), else from PyPI."""
    if importlib.util.find_spec("vllm") is None:
        whl = next((p for d in range(1, 7) for p in glob.glob("/kaggle/input/" + "*/" * d + "vllm-*.whl")), None)
        args = ["--no-index", "--find-links", os.path.dirname(whl), VLLM_VERSION] if whl else [VLLM_VERSION]
        print("installing vllm from", args[0], flush=True)
        pip(*args)
    for mod in ["torchaudio", "torchcodec"]:
        if importlib.util.find_spec(mod) is None:
            continue
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True)
        if r.returncode:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", mod], check=True)


def find_model_dir(name_part: str = None, model_type: str = None, root="/kaggle/input"):
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        if name_part and name_part.lower() in cfg.lower():
            return os.path.dirname(cfg)
        if model_type:
            try:
                if json.load(open(cfg)).get("model_type") == model_type:
                    return os.path.dirname(cfg)
            except Exception:
                pass
    return None


def find_data_dir():
    c = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "taxonomy_v1.csv"))]
    return os.path.dirname(c[0])


def load_image(path, max_pixels):
    from PIL import Image, ImageOps
    im = Image.open(path)
    s = math.sqrt(max_pixels / (im.width * im.height))
    if s < 1:
        im.draft("RGB", (int(im.width * s), int(im.height * s)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    s = math.sqrt(max_pixels / (im.width * im.height))
    if s < 1:
        im = im.resize((max(32, int(im.width * s)), max(32, int(im.height * s))), Image.BICUBIC)
    return im


def boot_engine(model_dir, with_images: bool, max_len: int, max_seqs: int, max_pixels=768 * 768, ladder=None, seed=42):
    """Try a ladder of engine configurations; returns (llm, processor, config_used)."""
    from vllm import LLM
    from transformers import AutoProcessor
    import torch
    tp = max(1, len(gpu_info()))
    ladder = ladder or [dict(eager=False), dict(eager=True), dict(eager=True, max_seqs=max(4, max_seqs // 2), max_len=max(2048, max_len - 1024))]
    last = None
    for step in ladder:
        eager = step.get("eager", False); ms = step.get("max_seqs", max_seqs); ml = step.get("max_len", max_len)
        kw = dict(model=model_dir, dtype="half", tensor_parallel_size=tp, seed=seed, max_model_len=ml, max_num_seqs=ms, gpu_memory_utilization=0.90,
                  enforce_eager=eager, mamba_ssm_cache_dtype="float32", max_logprobs=40, limit_mm_per_prompt={"image": 1 if with_images else 0, "video": 0},
                  disable_custom_all_reduce=True)
        if with_images:
            kw["mm_processor_kwargs"] = {"min_pixels": 256 * 32 * 32, "max_pixels": max_pixels}
        if not eager:
            kw["max_cudagraph_capture_size"] = ms
        try:
            t = time.time(); llm = LLM(**kw)
            print(f"engine up in {time.time() - t:.0f}s: eager={eager} max_len={ml} max_seqs={ms} images={with_images}", flush=True)
            proc = AutoProcessor.from_pretrained(model_dir)
            if with_images:
                ip = proc.image_processor; ip.size = {"shortest_edge": 256 * 32 * 32, "longest_edge": max_pixels}
            return llm, proc, dict(eager=eager, max_len=ml, max_seqs=ms)
        except Exception as e:  # noqa
            last = e; print("BOOT FAILED", step, repr(e)[:600], flush=True)
            try:
                from vllm.distributed.parallel_state import destroy_model_parallel; destroy_model_parallel()
            except Exception:
                pass
            import gc; gc.collect(); torch.cuda.empty_cache()
    raise RuntimeError(f"all engine configurations failed: {last!r}")


def shutdown_engine(llm):
    import torch, gc
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel; destroy_model_parallel()
    except Exception:
        pass
    del llm; gc.collect(); torch.cuda.empty_cache()


def chat(proc, content, think: bool):
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=think)


class ChunkCache:
    """Per-row CSV cache: rows already present (same trace_id + same key) are skipped; flushed after every chunk."""

    def __init__(self, path: str, key_col: str = "cache_key"):
        self.path, self.key_col = path, key_col
        self.rows = {}
        srcs = [path] + sorted({p for d in range(1, 7) for p in glob.glob("/kaggle/input/" + "*/" * d + os.path.basename(path))})
        for p in srcs:
            if os.path.exists(p):
                d = pd.read_csv(p)
                for rec in d.to_dict("records"):
                    self.rows.setdefault(rec["trace_id"], rec)
        if self.rows:
            print(f"cache {os.path.basename(path)}: restored {len(self.rows)} rows", flush=True)

    def has(self, trace_id, key=None):
        r = self.rows.get(trace_id)
        return r is not None and (key is None or str(r.get(self.key_col, "")) == str(key))

    def put(self, rec: dict):
        self.rows[rec["trace_id"]] = rec

    def flush(self):
        pd.DataFrame(list(self.rows.values())).to_csv(self.path, index=False)

    def frame(self):
        return pd.DataFrame(list(self.rows.values()))


def generate_chunked(llm, requests, sampling, cache: ChunkCache, make_record, chunk=64, label="gen"):
    """requests: list of (trace_id, cache_key, request_dict_or_prompt). make_record(trace_id, output) -> dict."""
    todo = [(t, k, q) for t, k, q in requests if not cache.has(t, k)]
    print(f"[{label}] cached {len(requests) - len(todo)} | todo {len(todo)}", flush=True)
    t0 = time.time(); n_tok = 0
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        outs = llm.generate([q for _, _, q in part], sampling, use_tqdm=False)
        for (t, k, _), o in zip(part, outs):
            rec = make_record(t, o); rec["trace_id"] = t; rec[cache.key_col] = k
            n_tok += len(o.outputs[0].token_ids); cache.put(rec)
        cache.flush()
        el = time.time() - t0; done = i + len(part)
        print(f"[{label}] {done}/{len(todo)} {el / 60:.1f} min | {el / done:.2f} s/row | gen {n_tok / max(el, 1):.0f} tok/s | ETA {el / done * (len(todo) - done) / 60:.1f} min", flush=True)
    return cache.frame()
