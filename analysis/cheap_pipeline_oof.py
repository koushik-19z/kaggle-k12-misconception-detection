"""What does the CPU-only pipeline (prior + TF-IDF on machine transcripts + answer gate) score on the 500 rf0 held-out rows?
The TF-IDF member is trained on GOLD transcripts of the other 1,000 rows and scored on the reader's MACHINE transcripts of the 500.
Gate/blend parameters are fitted nested (5-fold) within the 500 rows."""
import sys, pathlib, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import map3, top3_from_proba, Priors
from answers import answers_match
from tfidf_member import Member, doc, last_line
from stack import to_logp, fit_blend, score_matrix

root = pathlib.Path(sys.argv[1]); oof_csv = pathlib.Path(sys.argv[2])
tr = pd.read_csv(root / "train.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; none_i = c2i["NONE"]
rd = pd.read_csv(oof_csv).set_index("trace_id")
held = tr[tr.trace_id.isin(rd.index)].reset_index(drop=True); rest = tr[~tr.trace_id.isin(rd.index)]
print("held-out rows", len(held), "| training rows for members", len(rest))
y = held.root_code.values; y_idx = held.root_code.map(c2i).values
fac = held.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
# members
P_prior = Priors(classes, 8, 16).fit(rest).predict(held)[0]
gold_docs = [doc(r, r.transcription_steps, answers_match(last_line(r.transcription_steps), r.correct_answer)) for r in rest.itertuples()]
m = Member(classes).fit(gold_docs, rest.question_id.values, rest.root_code.values)
mach_docs = [doc(r, rd.loc[r.trace_id, "text"], answers_match(str(rd.loc[r.trace_id, "final"]), r.correct_answer)) for r in held.itertuples()]
P_tfidf = m.predict(mach_docs, held.question_id.values)
gold_docs_h = [doc(r, r.transcription_steps, answers_match(last_line(r.transcription_steps), r.correct_answer)) for r in held.itertuples()]
P_tfidf_gold = m.predict(gold_docs_h, held.question_id.values)
for name, P in [("prior", P_prior), ("tfidf on machine", P_tfidf), ("tfidf on gold (ceiling)", P_tfidf_gold)]:
    print(f"  {name:26s} MAP@3 {map3(y, top3_from_proba(P, classes)):.4f}")
# gate features
lvl = np.array([answers_match(str(rd.loc[t, 'final']), k) for t, k in zip(held.trace_id, held.correct_answer)])
pm = rd.loc[held.trace_id, "p_match"].fillna(0.5).values.astype(float)
F = np.c_[(lvl == 2), (lvl == 1), pm, P_prior[:, none_i], P_tfidf[:, none_i]].astype(float)
print(f"gate raw signals: reader flag acc {((pm > 0.5) == fac).mean():.3f} | symbolic exact acc {((lvl == 2) == fac).mean():.3f} | both agree & correct {(((pm > 0.5) & (lvl == 2)) == fac).mean():.3f}")
skf = StratifiedKFold(5, shuffle=True, random_state=0); g = np.zeros(len(held)); fold = np.zeros(len(held), int)
for k, (a, b) in enumerate(skf.split(F, fac)):
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(F[a], fac[a]); p = np.clip(lr.predict_proba(F[b])[:, 1], 1e-4, 1 - 1e-4); g[b] = np.log(p / (1 - p)); fold[b] = k
print(f"gate nested accuracy {((g > 0) == fac).mean():.3f} | AUC-ish: P(NONE|g>0) {np.mean(y[g > 0] == 'NONE'):.3f}, P(NONE|g<=0) {np.mean(y[g <= 0] == 'NONE'):.3f}")
# nested blend
rng = np.random.RandomState(0)
for name, mems in [("prior + gate", [P_prior]), ("prior + tfidf + gate", [P_prior, P_tfidf])]:
    L = [to_logp(P) for P in mems]; nested = np.zeros(len(held))
    for k in range(5):
        msk = fold != k
        (w, b0, beta), _ = fit_blend([x[msk] for x in L], g[msk], y_idx[msk], none_i, rng, restarts=8)
        s = score_matrix([x[~msk] for x in L], w, b0, beta, g[~msk], none_i)
        top = np.argsort(-s, 1)[:, :3]; hit = top == y_idx[~msk][:, None]; nested[~msk] = np.where(hit.any(1), 1 / (hit.argmax(1) + 1), 0)
    print(f"[{name}] nested MAP@3 {nested.mean():.4f} | answer-correct rows {nested[fac].mean():.4f} | wrong rows {nested[~fac].mean():.4f}")
