"""Reader inference with a trained adapter: transcribe a split (vLLM, HF fallback) and/or emit the 76-way head logits.

  python dgx/reader_infer.py --adapter adapters/rf0  --split train --rfold 0 --name oof_rf0 --mode text     # held-out third (OOF)
  python dgx/reader_infer.py --adapter adapters/rf0  --split train --rfold 0 --name oof_rf0 --mode head
  python dgx/reader_infer.py --adapter adapters/star --split test  --name test --mode text
  python dgx/reader_infer.py --adapter adapters/star --split unlabelled --ids results/unlabelled_subset.csv --name unlabelled --mode text
Writes results/reader_<name>.csv (trace_id, text, final, match_flag, p_match, n_lines, cut) and results/head_<name>.npy (+ _ids.csv).
Run --mode text and --mode head as separate processes (vLLM does not hand its GPU memory back inside one process).
A vLLM failure exits with code 3; re-run the same command with --engine hf (HF generation, ~10x slower, same output; the CSV resumes).
"""
from __future__ import annotations

import argparse, json, pathlib, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reader_lib import ROOT, rfold_split, image_dir, load_adapter, head_logits, hf_transcribe, vllm_transcribe  # noqa: E402


def select_rows(a):
    df = pd.read_csv(f"{a.data}/{a.split}.csv")
    if a.split == "train" and a.rfold is not None:
        df = df[rfold_split(df) == a.rfold]
    if a.ids:
        keep = set(pd.read_csv(a.ids).trace_id)
        df = df[df.trace_id.isin(keep)]
    df = df.sort_values(["question_id", "trace_id"]).reset_index(drop=True)
    return df.head(a.limit) if a.limit else df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--split", default="test", choices=["test", "train", "unlabelled"])
    ap.add_argument("--rfold", type=int, default=None)
    ap.add_argument("--ids", default=None, help="CSV with a trace_id column: restrict to these rows")
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", default="text", choices=["text", "head"])
    ap.add_argument("--engine", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--base-model", default=None, help="override the base model path stored in the adapter (e.g. a local copy)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(pathlib.Path(a.adapter) / "epoch.json"))
    rows = select_rows(a); img_dir = image_dir(a.data, a.split); t0 = time.time()
    print(f"[infer {a.name}] {len(rows)} rows | split {a.split} | adapter {a.adapter} | mode {a.mode} | engine {a.engine}", flush=True)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if a.mode == "head":
        model, head, proc, meta = load_adapter(a.adapter, device, dtype, a.base_model)
        assert head is not None, "adapter has no head.pt"
        H = head_logits(model, head, proc, rows, img_dir, device, dtype, meta["max_pixels"], bs=a.bs)
        np.save(out / f"head_{a.name}.npy", H); rows[["trace_id"]].to_csv(out / f"head_{a.name}_ids.csv", index=False)
    else:
        csv = str(out / f"reader_{a.name}.csv")
        if a.engine == "vllm" and device == "cuda":
            try:
                vllm_transcribe(a.base_model or meta["model"], a.adapter, meta.get("r", 16), rows, img_dir, csv, meta["max_pixels"], max_new=a.max_new,
                                max_num_seqs=a.max_num_seqs, gpu_mem=a.gpu_mem)
            except Exception as e:
                # vLLM missing / LoRA mapping problem. Do NOT fall back in this process: vLLM (and its engine-core child) may still hold
                # most of the GPU memory. Exit 3; run_all.sh / the notebook re-run with --engine hf in a fresh process (the CSV resumes).
                print(f"[infer {a.name}] vLLM failed ({type(e).__name__}: {str(e)[:300]}) -> re-run with --engine hf", flush=True)
                sys.exit(3)
        else:
            model, _, proc, meta = load_adapter(a.adapter, device, dtype, a.base_model)
            hf_transcribe(model, proc, rows, img_dir, csv, device, dtype, meta["max_pixels"], bs=a.bs, max_new=a.max_new)
    print(f"[infer {a.name}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
