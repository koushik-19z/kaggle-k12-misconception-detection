"""Greedy generation of the "transcription / MATCH / ERROR / ROOT |" text with vLLM on a merged run (runs/<x>/merged).
Writes <run>/<split>_gen.csv, consumed by infer_vlm.py --gen_csv for the head pass.

Usage (vLLM venv): python gen_vllm.py --run runs/f0 --split val
"""
import argparse, json, os, sys, time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import vlm_data
from vlm_data import load_frames, build_hints, hint_text, messages
from common import make_folds

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--max_new", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.45)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor

    meta = json.load(open(os.path.join(args.run, "meta.json")))
    vlm_data.MAX_SIDE = meta["args"].get("max_side", 1024)
    tr, te, tax, classes, names = load_frames()
    folds = make_folds(tr, 5, 42)
    if args.split == "val":
        ref = tr.iloc[folds[meta["fold"]][0]]; rows = tr.iloc[folds[meta["fold"]][1]]; img_split = "train"
    else:
        ref = tr; rows = te; img_split = "test"
    if args.limit:
        rows = rows.iloc[:args.limit]
    by_q, by_t = build_hints(ref)
    mdir = os.path.join(args.run, "merged")
    proc = AutoProcessor.from_pretrained(mdir)

    reqs = []
    for r in rows.itertuples(index=False):
        msgs = messages(r, img_split, hint_text(r, by_q, by_t, names), False)
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        imgs = [c["image"] for c in msgs[1]["content"] if c["type"] == "image"]
        reqs.append({"prompt": prompt, "multi_modal_data": {"image": imgs}})
    llm = LLM(model=mdir, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=args.mem,
              limit_mm_per_prompt={"image": 2, "video": 0}, max_num_seqs=64, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new, stop=["ROOT |"])
    t0 = time.time()
    outs = llm.generate(reqs, sp)
    texts = [o.outputs[0].text.rstrip() + "\nROOT |" for o in outs]
    pd.DataFrame({"trace_id": rows.trace_id.values, "gen": texts}).to_csv(os.path.join(args.run, f"{args.split}_gen.csv"), index=False)
    print(f"generated {len(texts)} in {time.time()-t0:.0f}s")
