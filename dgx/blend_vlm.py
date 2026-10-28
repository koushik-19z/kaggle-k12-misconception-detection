"""Blend the end-to-end VLM head with the CPU stack (sub03) and the VLM's own generated MATCH flag.

score_c = w * log P_vlm(c) + (1 - w) * log softmax(stack)(c) + [c == NONE] * g * (MATCH==YES ? +1 : -1)
w, g are fitted on the fold-0 held-out rows (VLM trained on folds 1-4; stack scores there are nested OOF too),
then applied to the full-data VLM test predictions.

Usage: python blend_vlm.py --val_run runs/f0 --test_run runs/full --stack stack_sub03 --out subs/sub04.csv
"""
import argparse, json, os, re, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import make_folds, map3, top3_from_proba

ap = argparse.ArgumentParser()
ap.add_argument("--val_run", required=True)
ap.add_argument("--test_run", default="")
ap.add_argument("--stack", required=True)
ap.add_argument("--out", default="")
ap.add_argument("--w", type=float, default=-1.0, help="override the fitted VLM weight")
ap.add_argument("--g", type=float, default=-1.0, help="override the fitted MATCH gate")
ap.add_argument("--data", default=os.path.expanduser("~/Desktop/competitions/k12-misconception/data/competition_data"))
args = ap.parse_args()

tr = pd.read_csv(f"{args.data}/train.csv"); te = pd.read_csv(f"{args.data}/test.csv"); tax = pd.read_csv(f"{args.data}/taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; NONE = c2i["NONE"]
folds = make_folds(tr, 5, 42)
val_runs = [r for r in args.val_run.split(",") if r]
va_parts = [folds[json.load(open(os.path.join(r, "meta.json")))["fold"]][1] for r in val_runs]
va = np.concatenate(va_parts)


def logsm(s):
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def match_flag(gen):
    m = re.search(r"MATCH\s*\|\s*(YES|NO)", str(gen))
    return 0.0 if m is None else (1.0 if m.group(1) == "YES" else -1.0)


def load_run(run, split, ids):
    P = np.load(os.path.join(run, f"{split}_probs.npy"))
    g = pd.read_csv(os.path.join(run, f"{split}_gen.csv"))
    assert list(g.trace_id) == list(ids), "row order mismatch"
    return np.log(np.clip(P, 1e-6, 1)), g.gen.map(match_flag).values


S_stack = np.load(os.path.join(args.stack, "scores_nested_oof.npy"))
S_stack_te = np.load(os.path.join(args.stack, "scores_test.npy"))
_vp = [load_run(r, "val", tr.trace_id.values[v]) for r, v in zip(val_runs, va_parts)]
Lv = np.concatenate([p[0] for p in _vp]); Mv = np.concatenate([p[1] for p in _vp])
Ls = logsm(S_stack[va])
y = list(tr.root_code.values[va])
fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values[va]
E = np.eye(len(classes))[NONE]


def score(L, Lstack, M, w, g):
    return w * L + (1 - w) * Lstack + g * M[:, None] * E


def m3(S, yy):
    return map3(yy, top3_from_proba(S, classes))


print(f"val rows {len(va)} | VLM head alone {m3(Lv, y):.4f} | stack alone {m3(Ls, y):.4f}")
print(f"generated MATCH accuracy vs final_answer_correct: {((Mv > 0) == fac).mean():.3f} (missing {np.mean(Mv == 0):.3f})")
best = None
grid = []
for w in np.round(np.arange(0.0, 1.01, 0.05), 2):
    for g in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        sc = m3(score(Lv, Ls, Mv, w, g), y); grid.append((w, g, sc))
        if best is None or sc > best[2]:
            best = (w, g, sc)
# smooth choice: average the parameters of all grid points within 0.003 of the best (less noisy on 300 rows)
near = [(w, g) for w, g, sc in grid if sc >= best[2] - 0.003]
w_s, g_s = float(np.mean([a for a, _ in near])), float(np.mean([b for _, b in near]))
if args.w >= 0:
    w_s = args.w
if args.g >= 0:
    g_s = args.g
sv = score(Lv, Ls, Mv, w_s, g_s)
hit = np.array([m3(sv[i:i + 1], y[i:i + 1]) for i in range(len(y))])
print(f"best grid w={best[0]} g={best[1]} MAP@3 {best[2]:.4f} | smoothed w={w_s:.3f} g={g_s:.2f} MAP@3 {m3(sv, y):.4f} "
      f"(answer-correct rows {hit[fac].mean():.3f}, wrong rows {hit[~fac].mean():.3f})")
for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
    print(f"  w={w}: " + " ".join(f"g{g}={m3(score(Lv, Ls, Mv, w, g), y):.4f}" for g in [0.0, 0.5, 1.0, 2.0]))

if args.test_run and args.out:
    runs = [r for r in args.test_run.split(",") if r]
    parts = [load_run(r, "test", te.trace_id.values) for r in runs]
    Lt = np.mean([p[0] for p in parts], 0); Mt = np.mean([p[1] for p in parts], 0)
    print("test runs:", runs)
    st = score(Lt, logsm(S_stack_te), Mt, w_s, g_s)
    top = np.argsort(-st, 1)[:, :3]
    sub = pd.DataFrame({"trace_id": te.trace_id, "root_code": [" ".join(classes[j] for j in r) for r in top]})
    assert len(sub) == 3498 and sub.trace_id.is_unique
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sub.to_csv(args.out, index=False)
    print(f"test top-1 NONE share {(top[:, 0] == NONE).mean():.3f} | test MATCH=YES share {(Mt > 0).mean():.3f} | wrote {args.out}")
    json.dump(dict(w=w_s, g=g_s, val_map3=m3(sv, y), val_vlm=m3(Lv, y), val_stack=m3(Ls, y)),
              open(args.out.replace(".csv", "_report.json"), "w"), indent=1)
