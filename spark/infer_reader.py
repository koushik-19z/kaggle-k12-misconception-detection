"""Reader inference with a trained adapter (+ head): transcribe a split and emit head logits.

  python infer_reader.py --split test --adapter adapters/star --data /path/competition_data --out results
Writes results/reader_<split>.csv (trace_id, text, final, match_flag, p_match, ...) and results/head_<split>.npy (rows x 76). Resumable.
"""
from __future__ import annotations

import argparse, json, pathlib, sys, time
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_reader import load_base, Head, transcribe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train", "unlabelled"])
    ap.add_argument("--adapter", default=str(ROOT / "adapters" / "star"))
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    import torch
    from peft import PeftModel
    device = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if device == "cuda" else torch.float32
    meta = json.load(open(pathlib.Path(a.adapter) / "epoch.json")); classes = meta["classes"]
    t0 = time.time()
    model, proc = load_base(meta["model"], device, dtype, meta["max_pixels"])
    model = PeftModel.from_pretrained(model, a.adapter); model.eval()
    head = None
    if (pathlib.Path(a.adapter) / "head.pt").exists():
        head = Head(meta["hidden"], len(classes)).to(device); head.load_state_dict(torch.load(pathlib.Path(a.adapter) / "head.pt", map_location=device)); head.eval()
    df = pd.read_csv(f"{a.data}/{a.split}.csv")
    if a.nshards > 1:
        qo = {q: i for i, q in enumerate(sorted(df.question_id.unique()))}
        df = df[df.question_id.map(qo) % a.nshards == a.shard]
    df = df.sort_values("question_id").reset_index(drop=True)
    if a.limit: df = df.head(a.limit)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sfx = f"_shard{a.shard}" if a.nshards > 1 else ""
    print(f"[infer {a.split}] {len(df)} rows | adapter {a.adapter} | loaded in {time.time() - t0:.0f}s", flush=True)
    transcribe(model, head, proc, df, f"{a.data}/images/{a.split}", str(out / f"reader_{a.split}{sfx}.csv"), str(out / f"head_{a.split}{sfx}.npy"),
               classes, device, dtype, meta["max_pixels"], bs=a.bs, max_new=a.max_new)
    print(f"[infer {a.split}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
