"""Leave-one-out recall of candidate sets built from the question prior + same-question codes + NONE.
The diagnoser can only rank what is in the list, so this is the ceiling of a candidate-based reranker."""
import sys, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import make_folds, Priors

root = pathlib.Path(sys.argv[1])
tr = pd.read_csv(root / "train.csv")
CLASSES = sorted(tr.root_code.unique()); C2I = {c: i for i, c in enumerate(CLASSES)}
folds = make_folds(tr, 5, 42)
fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values

def cands_for(row, fit, pq, k):
    c = [CLASSES[j] for j in np.argsort(-pq)[:k]]
    same = fit[fit.question_id == row.question_id]
    for x in list(same.root_code) + ["NONE"]:
        if x not in c: c.append(x)
    return c

for k in [5, 8, 10, 12, 16]:
    hit = hit_wrong = n_wrong = 0; sizes = []
    for trn, va in folds:
        fit = tr.iloc[trn]; pr = Priors(CLASSES, 8, 16).fit(fit); PQ, _ = pr.predict(tr.iloc[va])
        for i, (idx, row) in enumerate(tr.iloc[va].iterrows()):
            c = cands_for(row, fit, PQ[i], k); sizes.append(len(c))
            h = row.root_code in c; hit += h
            if not fac[idx]:
                n_wrong += 1; hit_wrong += h
    print(f"prior top-{k:2d} + same-question codes + NONE: recall {hit / len(tr):.3f} | on wrong-answer rows {hit_wrong / n_wrong:.3f} | mean size {np.mean(sizes):.1f} max {max(sizes)}")

# topic-level union: also add codes seen in the same TOPIC (frequent ones) — how big does it get?
for k in [8, 12]:
    hit = 0; sizes = []
    for trn, va in folds:
        fit = tr.iloc[trn]; pr = Priors(CLASSES, 8, 16).fit(fit); PQ, PT = pr.predict(tr.iloc[va])
        for i, (idx, row) in enumerate(tr.iloc[va].iterrows()):
            c = cands_for(row, fit, PQ[i], k)
            for x in [CLASSES[j] for j in np.argsort(-PT[i])[:6]]:
                if x not in c: c.append(x)
            sizes.append(len(c)); hit += row.root_code in c
    print(f"prior top-{k} + same-q + NONE + topic top-6: recall {hit / len(tr):.3f} | mean size {np.mean(sizes):.1f} max {max(sizes)}")

# which true codes are missed by the top-12 variant?
miss = []
for trn, va in folds:
    fit = tr.iloc[trn]; pr = Priors(CLASSES, 8, 16).fit(fit); PQ, _ = pr.predict(tr.iloc[va])
    for i, (idx, row) in enumerate(tr.iloc[va].iterrows()):
        if row.root_code not in cands_for(row, fit, PQ[i], 12): miss.append(row.root_code)
print("missed codes (top-12 variant):", pd.Series(miss).value_counts().head(20).to_dict())
