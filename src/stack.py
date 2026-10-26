"""Nested-OOF stacking of diagnoser members + NONE gate -> submission.csv.

Usage: python stack.py <competition_data_dir> <members_dir> <out_dir> [--gate reader_train.csv reader_test.csv]
members_dir holds <tag>_train.npy (1500 x 76, OOF) and <tag>_test.npy (3498 x 76) pairs; the hierarchical prior is always added.
Score: s_c = sum_m w_m * log(P_m(c) + eps) + [c == NONE] * (b0 + beta * logit(p_none_gate)); top-3 by s.
(w, b0, beta) maximise MAP@3 on OOF via multi-start COBYLA; reported NESTED (fit on 4 folds of OOF rows, scored on the 5th).
"""
from __future__ import annotations

import json, sys, pathlib, itertools
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import map3, top3_from_proba, make_folds, Priors, oof_priors
from answers import answers_match

EPS = 1e-4


def load_members(mdir: pathlib.Path, classes):
    members = {}
    for p in sorted(mdir.glob("*_train.npy")):
        tag = p.name[:-len("_train.npy")]; q = mdir / f"{tag}_test.npy"
        if q.exists():
            tr, te = np.load(p), np.load(q)
            assert tr.shape[1] == len(classes) and te.shape[1] == len(classes), (tag, tr.shape, te.shape)
            members[tag] = (tr.astype(np.float64), te.astype(np.float64))
    return members


def to_logp(P):
    P = np.clip(P, 0, None); P = P / np.maximum(P.sum(1, keepdims=True), 1e-9)
    return np.log(P + EPS)


def score_matrix(logps, w, b0, beta, g, none_i):
    s = sum(wi * L for wi, L in zip(w, logps))
    s = s.copy(); s[:, none_i] += b0 + beta * g
    return s


def map3_from_scores(s, y_idx):
    top = np.argsort(-s, axis=1)[:, :3]
    hit = top == y_idx[:, None]
    return float(np.where(hit.any(1), 1.0 / (hit.argmax(1) + 1), 0.0).mean())


def fit_blend(logps, g, y_idx, none_i, rng, restarts=12):
    n = len(logps)
    def unpack(theta):
        w = np.clip(theta[:n], 0, None); w = w / max(w.sum(), 1e-9)
        return w, theta[n], theta[n + 1]
    def obj(theta):
        w, b0, beta = unpack(theta)
        return -map3_from_scores(score_matrix(logps, w, b0, beta, g, none_i), y_idx)
    best = None
    starts = [np.r_[np.ones(n) / n, 0.0, 1.0], np.r_[np.ones(n) / n, 0.0, 0.0]]
    for _ in range(restarts - 2):
        starts.append(np.r_[rng.dirichlet(np.ones(n)), rng.uniform(-1, 1), rng.uniform(0, 2)])
    for s0 in starts:
        r = minimize(obj, s0, method="COBYLA", options=dict(rhobeg=0.3, maxiter=400))
        if best is None or r.fun < best.fun:
            best = r
    return unpack(best.x), -best.fun


def gate_features(df, prior_pnone, reader=None):
    """Features for P(NONE): symbolic match level of the final answer, reader match prob, prior P(NONE|q)."""
    F = pd.DataFrame({"prior_pnone": prior_pnone})
    if reader is not None:
        rd = reader.set_index("trace_id").reindex(df.trace_id)
        lvl = np.array([answers_match(f, k) for f, k in zip(rd["final"].fillna(""), df.correct_answer)])
        F["sym2"] = (lvl == 2).astype(float); F["sym1"] = (lvl == 1).astype(float)
        F["p_match"] = rd["p_match"].fillna(0.5).values.astype(float)
        if "head_pnone" in rd:
            F["head_pnone"] = rd["head_pnone"].values.astype(float)   # raw (NaN allowed): main() aligns it across train and test
        for c in [c for c in rd.columns if c.startswith("gf_")]:
            F[c] = rd[c].fillna(0).values.astype(float)
    return F


def main():
    root = pathlib.Path(sys.argv[1]); mdir = pathlib.Path(sys.argv[2]); out = pathlib.Path(sys.argv[3]); out.mkdir(exist_ok=True, parents=True)
    reader_tr = reader_te = None
    if "--gate" in sys.argv:
        i = sys.argv.index("--gate"); reader_tr, reader_te = pd.read_csv(sys.argv[i + 1]), pd.read_csv(sys.argv[i + 2])
    oracle = "--oracle-gate" in sys.argv
    tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; none_i = c2i["NONE"]
    y_idx = tr.root_code.map(c2i).values; y = tr.root_code.values
    fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
    folds = make_folds(tr, 5, 42); fold = np.zeros(len(tr), int)
    for k, (_, va) in enumerate(folds):
        fold[va] = k
    oof_q, _ = oof_priors(tr, folds, classes, 8, 16); P_te, _ = Priors(classes, 8, 16).fit(tr).predict(te)
    members = {"prior": (oof_q, P_te)}; members.update(load_members(mdir, classes))
    names = list(members); print("members:", names)
    for n in names:
        print(f"  {n:24s} OOF MAP@3 {map3(y, top3_from_proba(members[n][0], classes)):.4f}")
    L_tr = [to_logp(members[n][0]) for n in names]; L_te = [to_logp(members[n][1]) for n in names]
    # ---- gate: nested logistic regression -> logit p_none
    F_tr = gate_features(tr, oof_q[:, none_i], reader_tr); F_te = gate_features(te, P_te[:, none_i], reader_te)
    for F_ in (F_tr, F_te):
        if "head_pnone" not in F_:
            F_["head_pnone"] = np.nan
    if F_tr.head_pnone.isna().all() or F_te.head_pnone.isna().all():
        F_tr = F_tr.drop(columns="head_pnone"); F_te = F_te.drop(columns="head_pnone")    # never fit on heads and predict on the prior
    else:
        for F_ in (F_tr, F_te):                                                        # positional fill of the odd missing row
            F_["head_pnone"] = np.where(F_.head_pnone.isna(), F_.prior_pnone, F_.head_pnone)
    g_tr = np.zeros(len(tr)); use_gate = reader_tr is not None or oracle
    if oracle:
        g_tr = np.where(fac, 4.0, -4.0); g_te = np.zeros(len(te))
        print("ORACLE gate (perfect final_answer_correct) in use: train only")
    elif use_gate:
        for k in range(5):
            m = fold != k
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(F_tr[m], fac[m])
            p = np.clip(lr.predict_proba(F_tr[~m])[:, 1], 1e-4, 1 - 1e-4); g_tr[~m] = np.log(p / (1 - p))
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(F_tr, fac)
        p = np.clip(lr.predict_proba(F_te)[:, 1], 1e-4, 1 - 1e-4); g_te = np.log(p / (1 - p))
        acc = ((g_tr > 0) == fac).mean(); print(f"gate OOF accuracy vs final_answer_correct: {acc:.3f} | coef {dict(zip(F_tr.columns, np.round(lr.coef_[0], 2)))}")
    else:
        g_te = np.zeros(len(te))
    rng = np.random.RandomState(0)
    # ---- optional group pooling: rows of the same question whose (normalised) final answers agree share scores (no labels used)
    pool_lam = 0.0
    if "--pool" in sys.argv and reader_tr is not None:
        from answers import norm_answer
        def groups(df, reader):
            rd = reader.set_index("trace_id").reindex(df.trace_id); keys = []
            for q, f in zip(df.question_id, rd["final"].fillna("")):
                n = norm_answer(f); keys.append((q, n) if n and n not in ("?", "none") else None)
            gid = {}; out = np.full(len(df), -1)
            for i, k in enumerate(keys):
                if k is not None: out[i] = gid.setdefault(k, len(gid))
            return out
        grp_tr, grp_te = groups(tr, reader_tr), groups(te, reader_te)
        print(f"pooling groups: train rows in a group of >=2: {np.mean([g >= 0 and (grp_tr == g).sum() >= 2 for g in grp_tr]):.3f} | test: {np.mean([g >= 0 and (grp_te == g).sum() >= 2 for g in grp_te]):.3f}")

        def pool(s, grp, lam):
            if lam <= 0: return s
            out = s.copy()
            for g in np.unique(grp[grp >= 0]):
                idx = np.where(grp == g)[0]
                if len(idx) >= 2: out[idx] = (1 - lam) * s[idx] + lam * s[idx].mean(0, keepdims=True)
            return out
    # ---- nested evaluation
    nested = np.zeros(len(tr)); per_fold = []
    for k in range(5):
        m = fold != k
        (w, b0, beta), fit_sc = fit_blend([L[m] for L in L_tr], g_tr[m], y_idx[m], none_i, rng)
        s = score_matrix([L[~m] for L in L_tr], w, b0, beta, g_tr[~m], none_i)
        if "--pool" in sys.argv and reader_tr is not None:
            # choose lambda on the fitting folds (pooling their OOF scores), apply to the held-out fold
            s_fit = score_matrix([L[m] for L in L_tr], w, b0, beta, g_tr[m], none_i)
            cands = [0.0, 0.25, 0.5, 0.75, 1.0]
            lam = max(cands, key=lambda l: map3_from_scores(pool(s_fit, grp_tr[m], l), y_idx[m]))
            gi = np.array([g >= 0 and (grp_tr[~m] == g).sum() >= 2 for g in grp_tr[~m]])
            if gi.any():
                print(f"  fold {k}: grouped held-out rows {gi.sum()} | MAP@3 unpooled {map3_from_scores(s[gi], y_idx[~m][gi]):.4f} -> pooled(lam={lam}) {map3_from_scores(pool(s, grp_tr[~m], lam)[gi], y_idx[~m][gi]):.4f}")
            s = pool(s, grp_tr[~m], lam); pool_lam += lam / 5
        top = np.argsort(-s, axis=1)[:, :3]; hit = top == y_idx[~m][:, None]
        nested[~m] = np.where(hit.any(1), 1.0 / (hit.argmax(1) + 1), 0.0)
        per_fold.append(dict(fold=k, fit=round(fit_sc, 4), held=round(float(nested[~m].mean()), 4), w=dict(zip(names, np.round(w, 3))), b0=round(float(b0), 3), beta=round(float(beta), 3)))
    w_tl = np.load(root.parent / "artifacts" / "oof_weights_testlike.npy") if (root.parent / "artifacts" / "oof_weights_testlike.npy").exists() else np.ones(len(tr))
    report = dict(members=names, nested_map3=float(nested.mean()), nested_testlike=float((nested * w_tl).sum() / w_tl.sum()),
                  nested_correct_rows=float(nested[fac].mean()), nested_wrong_rows=float(nested[~fac].mean()), per_fold=per_fold)
    print(json.dumps(report, indent=1))
    # ---- full fit -> test (default: average of the five fold-fitted parameter vectors = lower-variance than one COBYLA draw)
    if "--single-fit" in sys.argv:
        (w, b0, beta), fit_sc = fit_blend(L_tr, g_tr, y_idx, none_i, rng)
    else:
        W = np.array([[pf["w"][n] for n in names] for pf in per_fold]); w = W.mean(0); w = w / w.sum()
        b0 = float(np.mean([pf["b0"] for pf in per_fold])); beta = float(np.mean([pf["beta"] for pf in per_fold]))
        fit_sc = map3_from_scores(score_matrix(L_tr, w, b0, beta, g_tr, none_i), y_idx)
    print(f"full-fit OOF MAP@3 {fit_sc:.4f} | w {dict(zip(names, np.round(w, 3)))} b0 {b0:.3f} beta {beta:.3f}")
    s_te = score_matrix(L_te, w, b0, beta, g_te, none_i)
    if "--pool" in sys.argv and reader_tr is not None:
        s_te = pool(s_te, grp_te, pool_lam); print(f"group pooling applied to test with lambda {pool_lam:.2f}")
    # diagnostics: gate firing rate and top-1 NONE share, OOF vs test (host: splits stratified on root code -> shares should match)
    s_oof = score_matrix(L_tr, w, b0, beta, g_tr, none_i); oof_none = float((np.argmax(s_oof, 1) == none_i).mean())
    print(f"gate>0 share: OOF {float((g_tr > 0).mean()):.3f} vs test {float((g_te > 0).mean()):.3f} | top-1 NONE share: OOF {oof_none:.3f} vs test {float((np.argmax(s_te, 1) == none_i).mean()):.3f}")
    if "--match-none-share" in sys.argv:
        # shift the NONE score on test so its top-1 NONE share equals the OOF share (distribution matching, no label use)
        lo, hi = -5.0, 5.0
        for _ in range(40):
            mid = (lo + hi) / 2; share = float((np.argmax(s_te + np.eye(len(classes))[none_i] * mid, 1) == none_i).mean())
            lo, hi = (mid, hi) if share < oof_none else (lo, mid)
        s_te = s_te + np.eye(len(classes))[none_i] * mid; print(f"NONE share matched to OOF with shift {mid:+.3f}")
    top = np.argsort(-s_te, axis=1)[:, :3]
    sub = pd.DataFrame({"trace_id": te.trace_id, "root_code": [" ".join(classes[j] for j in row) for row in top]})
    assert len(sub) == len(te) and sub.trace_id.is_unique and sub.root_code.str.split().map(len).eq(3).all()
    sub.to_csv(out / "submission.csv", index=False)
    none_share = float((top[:, 0] == none_i).mean())
    report.update(full_fit_oof=fit_sc, weights=dict(zip(names, map(float, w))), b0=float(b0), beta=float(beta), test_none_share_top1=none_share)
    json.dump(report, open(out / "stack_report.json", "w"), indent=1)
    print(f"test top-1 NONE share {none_share:.3f} (train NONE share 0.337) | wrote {out / 'submission.csv'}")


if __name__ == "__main__":
    main()
