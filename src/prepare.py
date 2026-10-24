"""S0 groundwork (CPU): folds, reader targets, symbolic-matcher validation, priors, per-question candidate sets, exemplar lists.

Writes to <data_root>/../artifacts/ (never committed: derived from competition data).
Usage: python prepare.py <competition_data_dir>
"""
from __future__ import annotations

import json, re, sys, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import map3, top3_from_proba, make_folds, Priors, oof_priors, recall_at_k, norm_ans
from sklearn.model_selection import StratifiedKFold

root = pathlib.Path(sys.argv[1]); ART = root.parent / "artifacts"; ART.mkdir(exist_ok=True)
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
CLASSES = sorted(set(tax.id) | {"NONE"})  # 76 classes, taxonomy order + NONE
C2I = {c: i for i, c in enumerate(CLASSES)}
fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values

# ---------------------------------------------------------------- folds: 5-fold main (seed 42) + 3-fold reader split (seed 7)
folds = make_folds(tr, 5, 42)
fold = np.zeros(len(tr), int)
for k, (_, va) in enumerate(folds):
    fold[va] = k
vc = tr.root_code.value_counts(); strat = tr.root_code.where(tr.root_code.map(vc) >= 3, "RARE")
rfold = np.zeros(len(tr), int)
for k, (_, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=7).split(tr, strat)):
    rfold[va] = k
pd.DataFrame({"trace_id": tr.trace_id, "fold": fold, "rfold": rfold}).to_csv(ART / "folds.csv", index=False)
print("folds written; fold sizes", np.bincount(fold), "rfold sizes", np.bincount(rfold))


# ---------------------------------------------------------------- reader targets: gold transcript + FINAL + MATCH
def to_num(s):
    try:
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return float(s)
        m = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?", s)
        if m:
            return float(m.group(1)) / float(m.group(2))
    except Exception:
        return None
    return None


def norm2(s):
    s = norm_ans(s)
    s = re.sub(r"(rp\.?|km|cm|kg|gram|liter|hari|buku|orang|siswa|unit|derajat|°|%|m|g|l)\b", "", s)
    return s.rstrip(".")


def sym_match(student, key):
    a, b = norm2(student), norm2(key)
    if not a or a in {"?", "none"}:
        return 0
    if a == b or a.endswith("=" + b) or ("=" in a and a.split("=")[-1] == b):
        return 1
    na, nb = to_num(a.split("=")[-1]), to_num(b)
    return int(na is not None and nb is not None and abs(na - nb) < 1e-6 * max(1, abs(nb)))


from answers import answers_match as answers_match_v2, is_comment_line


def gold_final(t):
    lines = [l for l in str(t).splitlines() if l.strip()]
    if not lines:
        return "?"
    # prefer the last line that is not an annotator note / comment and carries something answer-like
    for l in reversed(lines):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip()
        s2 = re.sub(r"\[.*?\]", "", s).strip()
        if s2 and not is_comment_line(s2):
            return s2[:80]
    return "?"


tr["gold_final"] = tr.transcription_steps.map(gold_final)
tr["sym"] = [answers_match_v2(f, k) for f, k in zip(tr.gold_final, tr.correct_answer)]
agree = (tr.sym.astype(bool).values == fac)
print(f"symbolic matcher on gold FINAL: agreement {agree.mean():.3f} | recall(correct) {tr.sym[fac].mean():.3f} | specificity(wrong) {1 - tr.sym[~fac].mean():.3f}")
dis = tr[~agree][["correct_answer", "gold_final", "final_answer_correct", "root_code"]]
print("disagreements sample:"); print(dis.head(20).to_string())
tr["reader_target"] = [f"{str(t).strip()[:1400]}\nFINAL | {f}\nMATCH | {'YES' if c else 'NO'}" for t, f, c in zip(tr.transcription_steps, tr.gold_final, fac)]
tr[["trace_id", "gold_final", "sym", "reader_target"]].to_csv(ART / "reader_targets.csv", index=False)

# ---------------------------------------------------------------- priors (OOF + test), NONE-conditional
oof_q, oof_t = oof_priors(tr, folds, CLASSES, 8, 16)
pr = Priors(CLASSES, 8, 16).fit(tr); PQ_te, PT_te = pr.predict(te)
np.save(ART / "prior_oof.npy", oof_q.astype(np.float32)); np.save(ART / "prior_test.npy", PQ_te.astype(np.float32))
np.save(ART / "prior_topic_oof.npy", oof_t.astype(np.float32)); np.save(ART / "prior_topic_test.npy", PT_te.astype(np.float32))
y_idx = tr.root_code.map(C2I).values
print("prior OOF MAP@3 %.4f | recall@K %s" % (map3(tr.root_code, top3_from_proba(oof_q, CLASSES)), {k: round(v, 3) for k, v in recall_at_k(oof_q, y_idx).items()}))
json.dump({"classes": CLASSES}, open(ART / "classes.json", "w"))

# ---------------------------------------------------------------- candidate sets per (question, fold) and for test; exemplars
def cand_set(pq, same_codes, k=12):
    c = [CLASSES[j] for j in np.argsort(-pq) if CLASSES[j] != "NONE"][:k]
    for x in same_codes:
        if x not in c and x != "NONE":
            c.append(x)
    return c + ["NONE"]


cands, exemplars = {}, {}
for k, (trn, va) in enumerate(folds):
    fit = tr.iloc[trn]
    for i, idx in enumerate(va):
        r = tr.iloc[idx]
        same = fit[fit.question_id == r.question_id]
        cands[r.trace_id] = cand_set(oof_q[idx], list(same.root_code))
        # <=4 exemplars, <=2 per code, prefer diverse codes
        ex, per = [], {}
        for e in same.itertuples():
            if per.get(e.root_code, 0) < 2 and len(ex) < 4:
                ex.append(e.trace_id); per[e.root_code] = per.get(e.root_code, 0) + 1
        exemplars[r.trace_id] = ex
rec = np.mean([tr.root_code[i] in cands[t] for i, t in enumerate(tr.trace_id)])
print(f"OOF candidate recall (top-12 + same-question + NONE): {rec:.3f} | mean size {np.mean([len(v) for v in cands.values()]):.1f}")
for i, r in te.iterrows():
    same = tr[tr.question_id == r.question_id]
    cands[r.trace_id] = cand_set(PQ_te[i], list(same.root_code))
    ex, per = [], {}
    for e in same.itertuples():
        if per.get(e.root_code, 0) < 2 and len(ex) < 4:
            ex.append(e.trace_id); per[e.root_code] = per.get(e.root_code, 0) + 1
    exemplars[r.trace_id] = ex
json.dump(cands, open(ART / "candidates.json", "w")); json.dump(exemplars, open(ART / "exemplars.json", "w"))
print("test rows with >=1 exemplar: %.3f | with 4: %.3f" % (np.mean([len(exemplars[t]) > 0 for t in te.trace_id]), np.mean([len(exemplars[t]) == 4 for t in te.trace_id])))

# ---------------------------------------------------------------- test-question reweighting for OOF reporting (verifier A6 fix)
tc = te.question_id.value_counts(); trc = tr.question_id.value_counts()
w = tr.question_id.map(lambda q: tc.get(q, 0) / trc[q]).values
np.save(ART / "oof_weights_testlike.npy", w.astype(np.float32))
s = np.array([1.0 / (p.index(t) + 1) if t in p else 0.0 for t, p in zip(tr.root_code, top3_from_proba(oof_q, CLASSES))])
print("prior OOF MAP@3 raw %.4f | test-question-reweighted %.4f" % (s.mean(), (s * w).sum() / w.sum()))
print("artifacts written to", ART)
