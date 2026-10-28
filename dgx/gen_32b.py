"""Few-shot diagnosis with a large off-the-shelf Qwen3-VL (32B FP8) — no fine-tuning, no paid API.

Two ideas the fine-tuned 8B route does not use:
  * question-level retrieval: the gold annotations (transcription, root error, code) of the labelled rows that
    share this question are put in the prompt, so the model sees how this exact question is marked;
  * self-consistency: k samples are voted, which both ranks the top 3 and gives a usable confidence.

Writes <out>/<split>_codes.csv (trace_id, c1..c3, gen) and <out>/<split>_scores.npy (vote scores over classes).

Usage (vLLM venv): python gen_32b.py --split val --fold 0 --out runs/q32_f0 --k 5
"""
import argparse, json, os, re, sys, time
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import vlm_data
from vlm_data import load_frames, load_image, image_paths
from common import make_folds

SYSTEM = ("You are an expert Indonesian K-12 mathematics teacher marking handwritten working. "
          "Read the photo, transcribe the working, check the final answer against the key, find the FIRST major "
          "error, and name the ROOT misconception code. The root misconception is the single wrong idea the rest of "
          "the working depends on. Use NONE when there is no major misconception (correct working, or only a minor "
          "arithmetic slip that the taxonomy calls minor).\n\n## Taxonomy\n")


def taxonomy_text(tax):
    out = []
    for r in tax.itertuples():
        note = f" NOTE: {r.severity_note}" if isinstance(r.severity_note, str) else ""
        out.append(f"{r.id} | {r.name} | {r.description} | {r.nature}/{r.default_severity}{note}")
    out.append("NONE | no major misconception | the working is sound, or only a minor slip | -")
    return "\n".join(out)


def gold_examples(row, ref, k=4):
    """Gold annotations of labelled rows sharing this question (then this topic) - the retrieval step."""
    same = ref[ref.question_id == row.question_id]
    if len(same) < k:
        same = pd.concat([same, ref[(ref.topic_name == row.topic_name) & (ref.question_id != row.question_id)]])
    out = []
    for r in same.head(k).itertuples():
        err = ""
        try:
            m = [x for x in json.loads(r.misconceptions) if x.get("root")]
            if m:
                err = f"\nRoot error at {m[0].get('step')}: \"{m[0].get('span')}\" - {re.sub(r'\\s+', ' ', str(m[0].get('text', '')))[:300]}"
        except Exception:
            pass
        out.append(f"--- Marked example (same question)\nStudent working:\n{r.transcription_steps}\n"
                   f"Final answer correct: {r.final_answer_correct}{err}\nROOT | {r.root_code}")
    return "\n".join(out)


def user_text(row, ref, classes):
    ex = gold_examples(row, ref)
    return (f"Grade {row.grade} | Topic: {row.topic_name}\n"
            f"Question: {row.question_text}\nAnswer key: {row.correct_answer}\n\n"
            + (f"{ex}\n\n" if ex else "") +
            "Now mark the student working in the photo. Reply in exactly this form:\n"
            "L1 | <first line transcribed>\n(more L# lines as needed)\n"
            "MATCH | YES or NO (does the student's final answer equal the key?)\n"
            "ERROR | <step>: <what went wrong> (or 'none')\n"
            "ROOT | <most likely code>, <second>, <third>\n"
            "The three codes must be different and come from the taxonomy.")


def parse_codes(text, classes):
    m = re.search(r"ROOT\s*\|([^\n]*)", text)
    cand = re.findall(r"[A-Za-z]{3}-\d{2}|NONE", m.group(1) if m else "")
    out = []
    for c in cand:
        c = c.upper() if c.upper() in classes else c
        for cl in classes:
            if cl.upper() == c.upper() and cl not in out:
                out.append(cl)
    return out[:3]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-32B-Instruct-FP8")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--fold", type=int, default=0, help="which fold is held out when --split val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5, help="samples per row for self-consistency")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max_side", type=int, default=1536)
    ap.add_argument("--max_new", type=int, default=600)
    ap.add_argument("--mem", type=float, default=0.70)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor

    vlm_data.MAX_SIDE = args.max_side
    tr, te, tax, classes, names = load_frames()
    folds = make_folds(tr, 5, 42)
    if args.split == "val":
        ref, rows, img_split = tr.iloc[folds[args.fold][0]], tr.iloc[folds[args.fold][1]], "train"
    else:
        ref, rows, img_split = tr, te, "test"
    if args.limit:
        rows = rows.iloc[:args.limit]
    sysp = SYSTEM + taxonomy_text(tax)
    proc = AutoProcessor.from_pretrained(args.model)

    reqs = []
    for r in rows.itertuples(index=False):
        imgs = [load_image(p, args.max_side if i == 0 else vlm_data.Q_MAX_SIDE)
                for i, p in enumerate(image_paths(r, img_split))]
        msgs = [{"role": "system", "content": [{"type": "text", "text": sysp}]},
                {"role": "user", "content": [{"type": "image", "image": im} for im in imgs]
                 + [{"type": "text", "text": user_text(r, ref, classes)}]}]
        reqs.append({"prompt": proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                     "multi_modal_data": {"image": imgs}})

    llm = LLM(model=args.model, max_model_len=16384, gpu_memory_utilization=args.mem,
              limit_mm_per_prompt={"image": 2, "video": 0}, max_num_seqs=16, seed=0)
    sp = SamplingParams(temperature=0.0 if args.k == 1 else args.temp, top_p=0.95,
                        n=args.k, max_tokens=args.max_new, stop=["<|im_end|>"])
    t0 = time.time()
    outs = llm.generate(reqs, sp)
    print(f"generated {len(outs)} x{args.k} in {time.time() - t0:.0f}s", flush=True)

    S = np.zeros((len(outs), len(classes)), dtype=np.float32)
    recs = []
    c2i = {c: i for i, c in enumerate(classes)}
    for i, o in enumerate(outs):
        votes = Counter()
        for cand in o.outputs:
            cs = parse_codes(cand.text, classes)
            for rank, c in enumerate(cs):  # 1 / 0.5 / 0.33 per sample, summed over samples
                votes[c] += 1.0 / (rank + 1)
        for c, v in votes.items():
            S[i, c2i[c]] = v
        top = [c for c, _ in votes.most_common(3)] or ["NONE"]
        recs.append({"trace_id": rows.trace_id.values[i], "c1": top[0],
                     "c2": top[1] if len(top) > 1 else "", "c3": top[2] if len(top) > 2 else "",
                     "gen": o.outputs[0].text[-700:]})
    pd.DataFrame(recs).to_csv(f"{args.out}/{args.split}_codes.csv", index=False)
    np.save(f"{args.out}/{args.split}_scores.npy", S)
    json.dump({"model": args.model, "k": args.k, "temp": args.temp, "max_side": args.max_side,
               "split": args.split, "fold": args.fold}, open(f"{args.out}/meta32.json", "w"))

    if args.split == "val":
        from common import map3
        y = list(rows.root_code)
        top3 = [[r["c1"], r["c2"], r["c3"]] for r in recs]
        print(f"rows {len(y)} | top-1 {np.mean([t[0] == g for t, g in zip(top3, y)]):.4f} | MAP@3 {map3(y, top3):.4f}")
