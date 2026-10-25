"""Alternative stacker: pairwise (row, code) logistic regression over member features, nested-OOF evaluated, -> submission.

Features per (row, code): log P_m(c) and reciprocal rank_m(c) for each member m, is_NONE, is_NONE * gate logit, gate logit,
is_NONE * prior_pnone. Trained on all (row, code) pairs with code in the union of each member's top-K (K=10) plus the true code.
Usage: python stack_pairwise.py <competition_data_dir> <members_dir> <out_dir> --gate reader_train.csv reader_test.csv
"""
from __future__ import annotations

import json, sys, pathlib
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import map3, top3_from_proba, make_folds, Priors, oof_priors
from stack import load_members, to_logp, gate_features

K = 10


def build_pairs(logps, ranks, g, pn, none_i, rows, y_idx=None):
    """Return X (n_pairs x f), code index, row index, label."""
    n_m = len(logps); X, code, row, lab = [], [], [], []
    for i in rows:
        cand = set()
        for m in range(n_m):
            cand.update(np.argsort(-logps[m][i])[:K].tolist())
        if y_idx is not None:
            cand.add(int(y_idx[i]))
        cand.add(none_i)
        for c in cand:
            is_none = float(c == none_i)
            f = [logps[m][i, c] for m in range(n_m)] + [1.0 / (1.0 + ranks[m][i, c]) for m in range(n_m)] + [is_none, is_none * g[i], g[i], is_none * pn[i]]
            X.append(f); code.append(c); row.append(i); lab.append(float(y_idx[i] == c) if y_idx is not None else 0.0)
    return np.array(X), np.array(code), np.array(row), np.array(lab)


def scores_to_top3(score, code, row, n_rows, n_classes):
    S = np.full((n_rows, n_classes), -1e9)
    S[row, code] = score
    return np.argsort(-S, axis=1)[:, :3], S


def main():
    root = pathlib.Path(sys.argv[1]); mdir = pathlib.Path(sys.argv[2]); out = pathlib.Path(sys.argv[3]); out.mkdir(exist_ok=True, parents=True)
    i = sys.argv.index("--gate"); reader_tr, reader_te = pd.read_csv(sys.argv[i + 1]), pd.read_csv(sys.argv[i + 2])
    tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; none_i = c2i["NONE"]
    y_idx = tr.root_code.map(c2i).values; y = tr.root_code.values
    fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
    folds = make_folds(tr, 5, 42); fold = np.zeros(len(tr), int)
    for k, (_, va) in enumerate(folds):
        fold[va] = k
    oof_q, _ = oof_priors(tr, folds, classes, 8, 16); P_te_q, _ = Priors(classes, 8, 16).fit(tr).predict(te)
    members = {"prior": (oof_q, P_te_q)}; members.update(load_members(mdir, classes))
    drop = [a for a in sys.argv if a.startswith("--drop=")]
    for d in drop:
        for n in d.split("=")[1].split(","):
            members.pop(n, None)
    names = list(members); print("members:", names)
    L_tr = [to_logp(members[n][0]) for n in names]; L_te = [to_logp(members[n][1]) for n in names]
    R_tr = [np.argsort(np.argsort(-L, axis=1), axis=1) for L in L_tr]; R_te = [np.argsort(np.argsort(-L, axis=1), axis=1) for L in L_te]
    # gate (nested) exactly as in stack.py
    F_tr = gate_features(tr, oof_q[:, none_i], reader_tr); F_te = gate_features(te, P_te_q[:, none_i], reader_te)
    g_tr = np.zeros(len(tr))
    for k in range(5):
        m = fold != k; lr = LogisticRegression(C=1.0, max_iter=2000).fit(F_tr[m], fac[m])
        p = np.clip(lr.predict_proba(F_tr[~m])[:, 1], 1e-4, 1 - 1e-4); g_tr[~m] = np.log(p / (1 - p))
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(F_tr, fac); p = np.clip(lr.predict_proba(F_te)[:, 1], 1e-4, 1 - 1e-4); g_te = np.log(p / (1 - p))
    pn_tr, pn_te = oof_q[:, none_i], P_te_q[:, none_i]
    # nested evaluation of the pairwise stacker
    nested = np.zeros(len(tr))
    for k in range(5):
        trn = np.where(fold != k)[0]; va = np.where(fold == k)[0]
        X, code, row, lab = build_pairs(L_tr, R_tr, g_tr, pn_tr, none_i, trn, y_idx)
        sc = StandardScaler().fit(X); clf = LogisticRegression(C=0.5, max_iter=4000, class_weight={0: 1.0, 1: 3.0}).fit(sc.transform(X), lab)
        Xv, codev, rowv, _ = build_pairs(L_tr, R_tr, g_tr, pn_tr, none_i, va, None)
        s = clf.decision_function(sc.transform(Xv)); top, _ = scores_to_top3(s, codev, rowv, len(tr), len(classes))
        hit = top[va] == y_idx[va][:, None]; nested[va] = np.where(hit.any(1), 1.0 / (hit.argmax(1) + 1), 0.0)
    rep = dict(members=names, nested_map3=float(nested.mean()), nested_correct_rows=float(nested[fac].mean()), nested_wrong_rows=float(nested[~fac].mean()))
    print(json.dumps(rep, indent=1))
    # full fit -> test
    X, code, row, lab = build_pairs(L_tr, R_tr, g_tr, pn_tr, none_i, np.arange(len(tr)), y_idx)
    sc = StandardScaler().fit(X); clf = LogisticRegression(C=0.5, max_iter=4000, class_weight={0: 1.0, 1: 3.0}).fit(sc.transform(X), lab)
    Xt, codet, rowt, _ = build_pairs(L_te, R_te, g_te, pn_te, none_i, np.arange(len(te)), None)
    s = clf.decision_function(sc.transform(Xt)); top, _ = scores_to_top3(s, codet, rowt, len(te), len(classes))
    sub = pd.DataFrame({"trace_id": te.trace_id, "root_code": [" ".join(classes[j] for j in r) for r in top]})
    assert len(sub) == len(te) and sub.root_code.str.split().map(len).eq(3).all()
    sub.to_csv(out / "submission.csv", index=False)
    rep["test_none_share_top1"] = float((top[:, 0] == none_i).mean())
    json.dump(rep, open(out / "stack_report.json", "w"), indent=1)
    print(f"test top-1 NONE share {rep['test_none_share_top1']:.3f} | wrote {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
