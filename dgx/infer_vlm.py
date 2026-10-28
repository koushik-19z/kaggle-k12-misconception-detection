"""Inference for the end-to-end Qwen3-VL diagnoser: greedy-generate the transcription/MATCH/ERROR text up to "ROOT |",
then read the 76-way head at that token.  Writes <out>/<name>_probs.npy (+ ids) and <name>_gen.csv.

Usage: python infer_vlm.py --run runs/f0 --split val      (fold rows held out by that run, hints from its training rows)
       python infer_vlm.py --run runs/full --split test
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import vlm_data
from vlm_data import load_frames, build_hints, hint_text, messages, fast_patch_embed
from common import make_folds, map3, top3_from_proba

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--split", choices=["val", "test"], required=True)
ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--max_new", type=int, default=448)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--gen_csv", default="", help="skip generation; use texts from gen_vllm.py")
args = ap.parse_args()
meta = json.load(open(os.path.join(args.run, "meta.json")))
vlm_data.MAX_SIDE = meta["args"].get("max_side", 1024)
margs = meta["args"]

tr, te, tax, classes, names = load_frames()
folds = make_folds(tr, 5, 42)
if args.split == "val":
    ref = tr.iloc[folds[meta["fold"]][0]]; rows = tr.iloc[folds[meta["fold"]][1]]; img_split = "train"
else:
    ref = tr; rows = te; img_split = "test"
by_q, by_t = build_hints(ref)
si, sn = map(int, args.shard.split("/"))
rows = rows.iloc[si::sn]
if args.limit:
    rows = rows.iloc[:args.limit]
name = f"{args.split}" + (f"_s{si}of{sn}" if sn > 1 else "")

proc = AutoProcessor.from_pretrained(margs["model"])
proc.tokenizer.padding_side = "left"
model = Qwen3VLForConditionalGeneration.from_pretrained(margs["model"], dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
fast_patch_embed(model)
model = PeftModel.from_pretrained(model, os.path.join(args.run, "lora")).merge_and_unload().eval()
head = torch.nn.Linear(model.config.text_config.hidden_size, len(classes)).cuda().float()
head.load_state_dict(torch.load(os.path.join(args.run, "head.pt")))
tok = proc.tokenizer

pre = pd.read_csv(args.gen_csv).set_index("trace_id")["gen"].to_dict() if args.gen_csv else None
probs, gens, ids = [], [], []
t0 = time.time()
rlist = list(rows.itertuples(index=False))
for b0 in range(0, len(rlist), args.bs):
    batch = rlist[b0:b0 + args.bs]
    convs = [messages(r, img_split, hint_text(r, by_q, by_t, names), False) for r in batch]
    if pre is None:
        enc = proc.apply_chat_template(convs, tokenize=True, return_dict=True, return_tensors="pt",
                                       add_generation_prompt=True, padding=True).to("cuda")
    if pre is not None:
        raw = [pre[r.trace_id] for r in batch]
    else:
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, stop_strings=["ROOT |"], tokenizer=tok)
        raw = [tok.decode(g, skip_special_tokens=True) for g in out[:, enc["input_ids"].shape[1]:]]
    texts = []
    for t in raw:
        t = str(t)
        k = t.find("ROOT |")
        t = (t[:k] if k >= 0 else t.rstrip()).rstrip() + ("\n" if not t[:k if k >= 0 else len(t)].endswith("\n") else "")
        texts.append(t.rstrip("\n") + "\nROOT |")
    # second pass: prompt + cleaned generation, head on the final token
    convs2 = [c + [{"role": "assistant", "content": [{"type": "text", "text": t}]}] for c, t in zip(convs, texts)]
    enc2 = proc.apply_chat_template(convs2, tokenize=True, return_dict=True, return_tensors="pt", padding=True)
    # drop the trailing "<|im_end|>\n" so that the last real token is the "|" of "ROOT |" (left padding keeps rows aligned at the end)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    ii = enc2["input_ids"]
    cut = []
    for r in ii.tolist():
        e = len(r)
        while e > 0 and r[e - 1] != im_end:
            e -= 1
        cut.append(len(r) - (e - 1))
    assert len(set(cut)) == 1, cut
    c = cut[0]
    enc2 = {k: (v[:, :-c] if k in ("input_ids", "attention_mask") else v) for k, v in enc2.items()}
    enc2 = {k: v.to("cuda") for k, v in enc2.items()}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(**enc2).last_hidden_state[:, -1].float()
        p = torch.softmax(head(h), -1).cpu().numpy()
    probs.append(p); gens += texts; ids += [r.trace_id for r in batch]
    done = b0 + len(batch)
    print(f"{done}/{len(rlist)} {time.time()-t0:.0f}s ({(time.time()-t0)/done:.2f}s/row)", flush=True)

P = np.concatenate(probs)
np.save(os.path.join(args.run, f"{name}_probs.npy"), P)
pd.DataFrame({"trace_id": ids, "gen": gens}).to_csv(os.path.join(args.run, f"{name}_gen.csv"), index=False)
if args.split == "val":
    y = rows.root_code.tolist()
    print("VAL MAP@3 head:", round(map3(y, top3_from_proba(P, classes)), 4), "n", len(y))
print("done", f"{time.time()-t0:.0f}s")
