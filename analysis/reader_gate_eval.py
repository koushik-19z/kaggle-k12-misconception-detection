"""Estimate the test-time pipeline honestly on the 500 rf0 held-out rows: members + blend fitted on the other 1,000 rows (public-OCR gate),
then the rf0 rows scored with (a) the public-OCR gate and (b) the fine-tuned READER gate (as test will be). Difference = expected gain of the
reader gate on test. Usage: python reader_gate_eval.py <competition_data_dir> <members_dir> <reader_oof_rf0.csv>"""
import sys, pathlib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import map3, make_folds, Priors, oof_priors
from answers import answers_match
from stack import load_members, to_logp, fit_blend, score_matrix, map3_from_scores

root, mdir, rf0 = (pathlib.Path(a) for a in sys.argv[1:4])
tr = pd.read_csv(root / "train.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; none_i = c2i["NONE"]
y_idx = tr.root_code.map(c2i).values; fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
folds = make_folds(tr, 5, 42); oof_q, _ = oof_priors(tr, folds, classes, 8, 16)
members = {"prior": (oof_q, None)}; members.update({k: (v[0], None) for k, v in load_members(mdir, classes).items()})
names = list(members); L = [to_logp(members[n][0]) for n in names]
pub = pd.read_csv(mdir / "reader_train.csv").set_index("trace_id").reindex(tr.trace_id)
rd = pd.read_csv(rf0).set_index("trace_id")
held = tr.trace_id.isin(rd.index).values; fit_rows = ~held
print(f"held-out rf0 rows {held.sum()} | fit rows {fit_rows.sum()}")


def gate_feats(final, pm, head):
    lvl = np.array([answers_match(f, k) for f, k in zip(final, tr.correct_answer)])
    return np.c_[oof_q[:, none_i], (lvl == 2), (lvl == 1), np.nan_to_num(pm, nan=0.5), head].astype(float)


F_pub = gate_feats(pub["final"].fillna(""), np.full(len(tr), np.nan), pub["head_pnone"].values)
F_rd = F_pub.copy()
rf = rd.reindex(tr.trace_id)
F_rd[held] = gate_feats(rf["final"].fillna(""), rf["p_match"].values, pub["head_pnone"].values)[held]
# gate LR for the fit rows: nested within the fit rows (public features); for the held-out rows: fit on all fit rows
g_fit = np.zeros(len(tr)); fold = np.zeros(len(tr), int)
for k, (_, va) in enumerate(folds):
    fold[va] = k
for k in range(5):
    m = fit_rows & (fold != k); v = fit_rows & (fold == k)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(F_pub[m], fac[m]); p = np.clip(lr.predict_proba(F_pub[v])[:, 1], 1e-4, 1 - 1e-4); g_fit[v] = np.log(p / (1 - p))
lr_pub = LogisticRegression(C=1.0, max_iter=2000).fit(F_pub[fit_rows], fac[fit_rows])
# reader-feature gate: trained on the held-out rows themselves is not allowed; instead train it on the fit rows' PUBLIC features but
# evaluate with reader features (same feature semantics: exact/value match flags, p_match replaces the missing one) -> conservative;
# also report an oracle-ish variant with a 5-fold LR inside the 500 rows.
for name, F_eval, mode in [("public-OCR gate (today's test pipeline)", F_pub, "pub"), ("reader gate, LR from public rows", F_rd, "pub"), ("reader gate, nested LR within rf0 rows", F_rd, "nested")]:
    g_eval = np.zeros(len(tr))
    if mode == "pub":
        p = np.clip(lr_pub.predict_proba(F_eval[held])[:, 1], 1e-4, 1 - 1e-4); g_eval[held] = np.log(p / (1 - p))
    else:
        idx = np.where(held)[0]; sub_fold = np.arange(len(idx)) % 5
        for k in range(5):
            a, b = idx[sub_fold != k], idx[sub_fold == k]
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(F_eval[a], fac[a]); p = np.clip(lr.predict_proba(F_eval[b])[:, 1], 1e-4, 1 - 1e-4); g_eval[b] = np.log(p / (1 - p))
    rng = np.random.RandomState(0)
    (w, b0, beta), fit_sc = fit_blend([x[fit_rows] for x in L], g_fit[fit_rows], y_idx[fit_rows], none_i, rng, restarts=8)
    s = score_matrix([x[held] for x in L], w, b0, beta, g_eval[held], none_i)
    sc = map3_from_scores(s, y_idx[held]); top = np.argmax(s, 1)
    hit = (np.argsort(-s, 1)[:, :3] == y_idx[held][:, None]); per = np.where(hit.any(1), 1 / (hit.argmax(1) + 1), 0)
    print(f"[{name}] gate acc {((g_eval[held] > 0) == fac[held]).mean():.3f} | MAP@3 on rf0 rows {sc:.4f} | correct rows {per[fac[held]].mean():.4f} | wrong rows {per[~fac[held]].mean():.4f} | NONE-top1 share {(top == none_i).mean():.3f}")
