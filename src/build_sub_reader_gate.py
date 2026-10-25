"""Submission builder: public-output members + blend fitted on all OOF rows (public-OCR gate), but the TEST gate uses the fine-tuned
reader's FINAL line + p_match (gate LR trained on the rf0 held-out rows, whose features come from the same reader).

Usage: python build_sub_reader_gate.py <competition_data_dir> <members_dir> <reader_oof_rf0.csv> <reader_test.csv> <out_dir>
"""
import sys, json, pathlib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import make_folds, Priors, oof_priors
from answers import answers_match
from stack import load_members, to_logp, fit_blend, score_matrix, map3_from_scores

root, mdir, rf0_csv, rte_csv, out = (pathlib.Path(a) for a in sys.argv[1:6]); out.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; none_i = c2i["NONE"]
y_idx = tr.root_code.map(c2i).values; fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
folds = make_folds(tr, 5, 42); fold = np.zeros(len(tr), int)
for k, (_, va) in enumerate(folds):
    fold[va] = k
oof_q, _ = oof_priors(tr, folds, classes, 8, 16); P_te_q, _ = Priors(classes, 8, 16).fit(tr).predict(te)
members = {"prior": (oof_q, P_te_q)}; members.update(load_members(mdir, classes)); names = list(members)
L_tr = [to_logp(members[n][0]) for n in names]; L_te = [to_logp(members[n][1]) for n in names]
pub_tr = pd.read_csv(mdir / "reader_train.csv").set_index("trace_id").reindex(tr.trace_id)
pub_te = pd.read_csv(mdir / "reader_test.csv").set_index("trace_id").reindex(te.trace_id)
rd0 = pd.read_csv(rf0_csv).set_index("trace_id"); rte = pd.read_csv(rte_csv).set_index("trace_id").reindex(te.trace_id)
print("reader test rows:", rte["text"].notna().sum(), "/", len(te), "| p_match nan share %.3f | MATCH YES share %.3f" % (rte["p_match"].isna().mean(), (rte["match_flag"] == "YES").mean()))


def feats(df, prior_pn, final, pm, head):
    lvl = np.array([answers_match(f, k) for f, k in zip(final, df.correct_answer)])
    return np.c_[prior_pn, (lvl == 2), (lvl == 1), np.nan_to_num(pm, nan=0.5), head].astype(float)


# (1) OOF gate with public features (all 1,500 rows, nested) -> blend parameters exactly as in stack.py (fold-averaged)
F_pub = feats(tr, oof_q[:, none_i], pub_tr["final"].fillna(""), np.full(len(tr), np.nan), pub_tr["head_pnone"].values)
g_tr = np.zeros(len(tr))
for k in range(5):
    m = fold != k; lr = LogisticRegression(C=1.0, max_iter=2000).fit(F_pub[m], fac[m]); p = np.clip(lr.predict_proba(F_pub[~m])[:, 1], 1e-4, 1 - 1e-4); g_tr[~m] = np.log(p / (1 - p))
rng = np.random.RandomState(0); per = []
for k in range(5):
    m = fold != k; (w, b0, beta), _ = fit_blend([x[m] for x in L_tr], g_tr[m], y_idx[m], none_i, rng); per.append((w, b0, beta))
w = np.mean([p[0] for p in per], 0); w /= w.sum(); b0 = float(np.mean([p[1] for p in per])); beta = float(np.mean([p[2] for p in per]))
print("blend", dict(zip(names, np.round(w, 3))), "b0 %.3f beta %.3f" % (b0, beta))
# (2) reader-feature gate: LR trained on the rf0 rows (reader finals + p_match), applied to the reader's test output
held = tr.trace_id.isin(rd0.index).values; rf = rd0.reindex(tr.trace_id)
F_rd = feats(tr, oof_q[:, none_i], rf["final"].fillna(""), rf["p_match"].values, pub_tr["head_pnone"].values)
lr_rd = LogisticRegression(C=1.0, max_iter=2000).fit(F_rd[held], fac[held])
print("reader gate LR coef", np.round(lr_rd.coef_[0], 2), "| train-fit acc %.3f" % ((lr_rd.predict(F_rd[held]) == fac[held]).mean()))
F_te = feats(te, P_te_q[:, none_i], rte["final"].fillna(""), rte["p_match"].values, pub_te["head_pnone"].values)
p = np.clip(lr_rd.predict_proba(F_te)[:, 1], 1e-4, 1 - 1e-4); g_te = np.log(p / (1 - p))
s_te = score_matrix(L_te, w, b0, beta, g_te, none_i); top = np.argsort(-s_te, 1)[:, :3]
sub = pd.DataFrame({"trace_id": te.trace_id, "root_code": [" ".join(classes[j] for j in r) for r in top]})
assert len(sub) == len(te) and sub.root_code.str.split().map(len).eq(3).all()
sub.to_csv(out / "submission.csv", index=False)
rep = dict(members=names, weights=dict(zip(names, map(float, w))), b0=b0, beta=beta, test_gate_pos_share=float((g_te > 0).mean()),
           test_none_top1_share=float((top[:, 0] == none_i).mean()), oof_gate_pos_share=float((g_tr > 0).mean()))
json.dump(rep, open(out / "report.json", "w"), indent=1)
print(json.dumps(rep, indent=1)); print("wrote", out / "submission.csv")
