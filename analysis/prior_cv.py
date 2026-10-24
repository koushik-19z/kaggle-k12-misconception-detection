"""CPU experiments on the labelled CSV: prior CV, and ORACLE upper bounds that tell us where the score lives.

Oracles (using the gold final_answer_correct flag that test rows do NOT have):
  O1  perfect NONE/not-NONE split + question prior for the rest  -> value of a perfect answer checker
  O2  O1 + transcription-based (question, student answer) memory  -> value of reading the answer
"""
import sys, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import map3, top3_from_proba, make_folds, Priors, oof_priors, recall_at_k

root = pathlib.Path(sys.argv[1])
tr = pd.read_csv(root / "train.csv")
CLASSES = sorted(tr.root_code.unique())
C2I = {c: i for i, c in enumerate(CLASSES)}
y = tr.root_code.values
y_idx = tr.root_code.map(C2I).values
folds = make_folds(tr, 5, 42)

print("all-NONE MAP@3: %.4f" % map3(y, [["NONE"]] * len(tr)))
best = None
for a_q in [0.5, 1, 2, 4, 8, 16]:
    for a_t in [1, 3, 5, 10, 16, 32]:
        oq, ot = oof_priors(tr, folds, CLASSES, a_q, a_t)
        sc = map3(y, top3_from_proba(oq, CLASSES))
        if best is None or sc > best[0]:
            best = (sc, a_q, a_t, oq, ot)
sc, A_Q, A_T, oof_q, oof_t = best
print(f"question prior CV MAP@3 = {sc:.4f} (a_q={A_Q}, a_t={A_T}); topic-only = {map3(y, top3_from_proba(oof_t, CLASSES)):.4f}")
print("prior recall@K:", {k: round(v, 3) for k, v in recall_at_k(oof_q, y_idx).items()})

# ---- Oracle O1: perfect final_answer_correct knowledge
fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
P = oof_q.copy()
none_i = C2I["NONE"]
# when answer correct: put NONE first, keep prior order for ranks 2-3; when wrong: remove NONE from the top (push to rank 3 at most)
P_o1 = P.copy()
P_o1[fac, none_i] = 10.0
P_o1[~fac, none_i] = P_o1[~fac, none_i] * 0.0  # drop NONE entirely for wrong answers
print(f"ORACLE O1 (perfect answer check + question prior): {map3(y, top3_from_proba(P_o1, CLASSES)):.4f}")
# softer: keep NONE at rank 3 for wrong answers (2% of wrong answers are NONE)
P_o1b = P.copy(); P_o1b[fac, none_i] = 10.0
P_o1b[~fac, none_i] = -1  # lowest -> never in top3 unless fewer than 3 classes
print(f"ORACLE O1 (same, NONE pushed out of top-3 when wrong): {map3(y, top3_from_proba(P_o1b, CLASSES)):.4f}")
# subset scores
t3 = top3_from_proba(P_o1, CLASSES)
print("  on answer-correct rows: %.4f  | on answer-wrong rows: %.4f" % (
    map3(y[fac], [t3[i] for i in np.where(fac)[0]]), map3(y[~fac], [t3[i] for i in np.where(~fac)[0]])))
print("  prior recall@K on answer-wrong rows (NONE removed):", {k: round(v, 3) for k, v in recall_at_k(P_o1[~fac], y_idx[~fac]).items()})

# ---- within-question structure for wrong answers: how many distinct codes per question among wrong rows?
w = tr[~fac]
g = w.groupby("question_id").root_code.agg(["count", "nunique"])
print("\nwrong-answer rows: %d | questions: %d | mean codes/question %.2f | share of rows whose code is the question's top code: %.3f" % (
    len(w), len(g), g["nunique"].mean(), w.groupby("question_id").root_code.transform(lambda s: s == s.value_counts().index[0]).mean()))
# leave-one-out: for a wrong row, is its code among the OTHER wrong rows of the same question? (upper bound for pure memory)
hit1 = hit3 = 0
for q, d in w.groupby("question_id"):
    codes = d.root_code.tolist()
    for i, c in enumerate(codes):
        others = codes[:i] + codes[i + 1:]
        vc = pd.Series(others).value_counts()
        hit1 += bool(len(vc)) and vc.index[0] == c
        hit3 += c in set(vc.index[:3])
print("LOO within-question memory on wrong rows: top1 %.3f, top3 %.3f" % (hit1 / len(w), hit3 / len(w)))

# ---- class composition of errors the prior cannot see
print("\ncodes of wrong-answer rows NOT recoverable by LOO memory (sample of 15):")
miss = []
for q, d in w.groupby("question_id"):
    codes = d.root_code.tolist()
    for i, c in enumerate(codes):
        if c not in set(codes[:i] + codes[i + 1:]):
            miss.append(c)
print(pd.Series(miss).value_counts().head(15).to_dict())
np.save(root.parent / "oof_prior_q.npy", oof_q)
