"""(question, student's final answer) -> root_code memory, read off the VLM's own transcription.

The stack already pools rows whose answers agree, but it reads the student's answer from the weak public OCR.
The fine-tuned VLM transcribes the working with ~0.89 answer accuracy, so the same idea gets a much better key:
students of one question who arrive at the same wrong value usually made the same mistake.

Train side uses the gold transcription_steps; val/test use <run>/<split>_gen.csv. Leave-one-out on the train side
so a val row never sees itself. Evaluation prints coverage (how often the key is known) and MAP@3.

  python dgx/answer_memory.py --val_run runs/f0 --stack stack_sub03                       # measure
  python dgx/answer_memory.py --val_run runs/f0 --test_run runs/full --stack stack_sub03 --out subs/x.csv
"""
import argparse, json, os, re, sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from answers import norm_answer
from common import make_folds, map3, top3_from_proba


def final_answer(text):
    """Last transcribed line of a working -> normalised answer string ('' when unusable)."""
    body = str(text).split("MATCH |")[0]
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    lines = [re.sub(r"^L\d+\s*\|\s*", "", l) for l in lines if re.match(r"^L\d+\s*\|", l)] or lines
    for l in reversed(lines):
        n = norm_answer(l)
        if n and n not in ("?", "none") and re.search(r"\d|benar|salah|ya|tidak", n):
            return n
    return ""


def build(ref_keys, ref_codes, classes, alpha=0.7):
    """(question, answer) -> smoothed log-probability vector over classes."""
    tab = defaultdict(Counter)
    for k, c in zip(ref_keys, ref_codes):
        if k[1]:
            tab[k][c] += 1
    return tab


def lookup(tab, key, classes, prior, alpha=0.7, drop=None):
    c = Counter(tab.get(key, {}))
    if drop is not None and c.get(drop):      # leave-one-out for train rows
        c[drop] -= 1
        if c[drop] <= 0:
            del c[drop]
    n = sum(c.values())
    if n == 0:
        return prior, 0
    v = np.array([c.get(cl, 0) for cl in classes], dtype=np.float64)
    return (v + alpha * np.exp(prior) * n) / (n * (1 + alpha)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_run", required=True, help="run holding val_gen.csv (its fold is the held-out one)")
    ap.add_argument("--test_run", default="")
    ap.add_argument("--stack", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--alpha", type=float, default=0.7, help="pull towards the question prior")
    ap.add_argument("--data", default=os.path.expanduser("~/Desktop/competitions/k12-misconception/data/competition_data"))
    a = ap.parse_args()

    tr = pd.read_csv(f"{a.data}/train.csv"); te = pd.read_csv(f"{a.data}/test.csv"); tax = pd.read_csv(f"{a.data}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); NONE = classes.index("NONE")
    fold = json.load(open(f"{a.val_run}/meta.json"))["fold"]
    va = make_folds(tr, 5, 42)[fold][1]
    val = tr.iloc[va]; ref = tr.drop(tr.index[va])

    # memory from the labelled rows the val fold did not use (gold transcriptions)
    ref_keys = [(q, final_answer(t)) for q, t in zip(ref.question_id, ref.transcription_steps)]
    tab = build(ref_keys, list(ref.root_code), classes)
    cov_ref = np.mean([bool(k[1]) for k in ref_keys])

    gprior = np.array([max(1e-6, (ref.root_code == c).mean()) for c in classes]); gprior /= gprior.sum()
    qprior = {}
    for q, g in ref.groupby("question_id"):
        v = np.array([(g.root_code == c).sum() for c in classes], dtype=float)
        qprior[q] = np.log((v + 2 * gprior) / (v.sum() + 2))

    def score_rows(rows, gen_csv, drop_self):
        gen = pd.read_csv(gen_csv)
        assert list(gen.trace_id) == list(rows.trace_id), "row order mismatch"
        P, hits = [], []
        for r, g in zip(rows.itertuples(), gen.gen):
            key = (r.question_id, final_answer(g))
            pri = qprior.get(r.question_id, np.log(gprior))
            v, n = lookup(tab, key, classes, pri, a.alpha, drop=(r.root_code if drop_self else None))
            P.append(np.log(np.clip(v if n else np.exp(pri), 1e-9, None))); hits.append(n)
        return np.array(P), np.array(hits)

    Lm, hits = score_rows(val, f"{a.val_run}/val_gen.csv", drop_self=True)
    y = list(val.root_code)
    m3 = lambda S: map3(y, top3_from_proba(S, classes))

    def lsm(s):
        s = s - s.max(1, keepdims=True); return s - np.log(np.exp(s).sum(1, keepdims=True))
    Ls = lsm(np.load(f"{a.stack}/scores_nested_oof.npy")[va])
    Lv = np.log(np.clip(np.load(f"{a.val_run}/val_probs.npy"), 1e-6, 1))
    gen = pd.read_csv(f"{a.val_run}/val_gen.csv").gen
    M = gen.map(lambda s: 1.0 if "MATCH | YES" in s else (-1.0 if "MATCH | NO" in s else 0.0)).values
    E = np.eye(len(classes))[NONE]

    print(f"answer extracted: train {cov_ref:.3f} of rows | val key seen in memory {np.mean(hits > 0):.3f} "
          f"(mean {hits[hits > 0].mean():.1f} rows per key)" if (hits > 0).any() else "no keys matched")
    print(f"memory alone {m3(Lm):.4f} | stack {m3(Ls):.4f} | VLM head {m3(Lv):.4f}")
    base = 0.25 * Lv + 0.75 * Ls + 0.12 * M[:, None] * E
    print(f"current best blend {m3(base):.4f}")
    best = None
    for u in np.round(np.arange(0, 0.81, 0.05), 2):
        s = m3(base + u * Lm)
        if best is None or s > best[1]:
            best = (u, s)
        if u in (0.1, 0.2, 0.3, 0.5, 0.8):
            print(f"  + {u:.2f} x memory: {s:.4f}")
    print(f"best memory weight u={best[0]} -> {best[1]:.4f} (vs {m3(base):.4f})")

    if a.test_run and a.out:
        Lmt, hitst = score_rows(te, f"{a.test_run}/test_gen.csv", drop_self=False)
        Lst = lsm(np.load(f"{a.stack}/scores_test.npy"))
        Lvt = np.log(np.clip(np.load(f"{a.test_run}/test_probs.npy"), 1e-6, 1))
        gt = pd.read_csv(f"{a.test_run}/test_gen.csv").gen
        Mt = gt.map(lambda s: 1.0 if "MATCH | YES" in s else (-1.0 if "MATCH | NO" in s else 0.0)).values
        st = 0.25 * Lvt + 0.75 * Lst + 0.12 * Mt[:, None] * E + best[0] * Lmt
        top = np.argsort(-st, 1)[:, :3]
        sub = pd.DataFrame({"trace_id": te.trace_id, "root_code": [" ".join(classes[j] for j in r) for r in top]})
        assert len(sub) == 3498 and sub.trace_id.is_unique
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        sub.to_csv(a.out, index=False)
        json.dump({"u": best[0], "val_map3": best[1], "test_key_coverage": float(np.mean(hitst > 0))},
                  open(a.out.replace(".csv", "_report.json"), "w"), indent=1)
        print(f"test key coverage {np.mean(hitst > 0):.3f} | wrote {a.out}")


if __name__ == "__main__":
    main()
