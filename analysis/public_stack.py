"""CPU-only members built on the PUBLIC baseline kernel's outputs (zero-shot Qwen3.5-9B OCR of every train/test row, its OOF/test blend probs).

Writes member matrices (my 76-class order, my 5 folds) to <members_dir> and reader-like CSVs for the gate, then prints OOF diagnostics.
Usage: python public_stack.py <competition_data_dir> <public_out_dir> <members_dir>
"""
import sys, json, re, pathlib
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import map3, top3_from_proba, make_folds, Priors, oof_priors
from answers import answers_match, norm_answer, is_comment_line
from tfidf_member import Member, doc, clean

root, pub, mdir = (pathlib.Path(a) for a in sys.argv[1:4]); mdir.mkdir(parents=True, exist_ok=True)
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; none_i = c2i["NONE"]
y = tr.root_code.values; y_idx = tr.root_code.map(c2i).values
fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
folds = make_folds(tr, 5, 42)

# ---- public OCR
ocr_tr = pd.read_csv(pub / "ocr_train_qwen3.5-9b.csv").set_index("trace_id")["ocr"].fillna("")
ocr_te = pd.read_csv(pub / "ocr_test_qwen3.5-9b.csv").set_index("trace_id")["ocr"].fillna("")
tr["ocr"] = tr.trace_id.map(ocr_tr).fillna(""); te["ocr"] = te.trace_id.map(ocr_te).fillna("")
print("OCR coverage: train %.3f test %.3f" % ((tr.ocr != "").mean(), (te.ocr != "").mean()))


def last_line(t):
    for l in reversed([l for l in str(t).splitlines() if l.strip()]):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip(); s2 = re.sub(r"\[.*?\]", "", s).strip()
        if s2 and not is_comment_line(s2):
            return s2
    return ""


def final_from_ocr(t):
    """Prefer an explicit answer line (Jadi/Jawab/=) near the end, else the last line."""
    lines = [re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip() for l in str(t).splitlines() if l.strip()]
    lines = [re.sub(r"\[.*?\]", "", l).strip() for l in lines]; lines = [l for l in lines if l]
    if not lines:
        return ""
    for l in reversed(lines[-3:]):
        if re.search(r"jadi|jawab|hasil|maka|∴|=", l, re.I):
            return l
    return lines[-1]


tr["ocr_final"] = tr.ocr.map(final_from_ocr); te["ocr_final"] = te.ocr.map(final_from_ocr)
lvl_tr = np.array([answers_match(f, k) for f, k in zip(tr.ocr_final, tr.correct_answer)])
lvl_te = np.array([answers_match(f, k) for f, k in zip(te.ocr_final, te.correct_answer)])
print("OCR final-answer matcher on train: exact acc %.3f | any acc %.3f | P(correct|exact) %.3f | P(correct|value) %.3f | P(correct|none) %.3f | counts %s" % (
    ((lvl_tr == 2) == fac).mean(), ((lvl_tr >= 1) == fac).mean(), fac[lvl_tr == 2].mean(), fac[lvl_tr == 1].mean() if (lvl_tr == 1).any() else float("nan"),
    fac[lvl_tr == 0].mean(), np.bincount(lvl_tr, minlength=3).tolist()))
print("test matcher levels:", np.bincount(lvl_te, minlength=3).tolist(), "| train share exact %.3f test %.3f" % ((lvl_tr == 2).mean(), (lvl_te == 2).mean()))

# ---- baseline probs -> my class order
meta = json.load(open(pub / "probs_meta_baseline.json"))
b_classes = meta["classes"]; b_tr_ids = meta["train_ids"]; b_te_ids = meta["test_ids"]
P_oof_b = np.load(pub / "probs_oof_baseline.npy"); P_te_b = np.load(pub / "probs_test_baseline.npy")
print("baseline meta oof_map3:", meta.get("oof_map3"), "| shapes", P_oof_b.shape, P_te_b.shape)


def remap(P, ids, target_ids):
    M = np.zeros((len(target_ids), len(classes)), np.float32); pos = {t: i for i, t in enumerate(ids)}
    cols = [c2i[c] for c in b_classes]
    for i, t in enumerate(target_ids):
        M[i, cols] = P[pos[t]]
    return M


B_tr = remap(P_oof_b, b_tr_ids, tr.trace_id); B_te = remap(P_te_b, b_te_ids, te.trace_id)
print("baseline OOF MAP@3 (their OOF, my metric): %.4f | on answer-correct rows %.4f | wrong rows %.4f" % (
    map3(y, top3_from_proba(B_tr, classes)), map3(y[fac], [t for t, f in zip(top3_from_proba(B_tr, classes), fac) if f]),
    map3(y[~fac], [t for t, f in zip(top3_from_proba(B_tr, classes), fac) if not f])))
np.save(mdir / "pubbase_train.npy", B_tr); np.save(mdir / "pubbase_test.npy", B_te)

# ---- prior
oof_q, _ = oof_priors(tr, folds, classes, 8, 16); P_te_q, _ = Priors(classes, 8, 16).fit(tr).predict(te)

# ---- TF-IDF LR on OCR text (noise-matched: OCR train -> OCR test)
docs_tr = [doc(r, r.ocr, l) for r, l in zip(tr.itertuples(), lvl_tr)]; docs_te = [doc(r, r.ocr, l) for r, l in zip(te.itertuples(), lvl_te)]
T_tr = np.zeros((len(tr), len(classes)), np.float32)
for trn, va in folds:
    m = Member(classes).fit([docs_tr[i] for i in trn], tr.question_id.values[trn], y[trn]); T_tr[va] = m.predict([docs_tr[i] for i in va], tr.question_id.values[va])
T_te = Member(classes).fit(docs_tr, tr.question_id.values, y).predict(docs_te, te.question_id.values)
print("TF-IDF LR on public OCR: OOF MAP@3 %.4f" % map3(y, top3_from_proba(T_tr, classes)))
np.save(mdir / "tfidf_ocr_train.npy", T_tr); np.save(mdir / "tfidf_ocr_test.npy", T_te)


# ---- within-question kNN on OCR text (TF-IDF cosine), soft vote of neighbours' codes
def knn_member(fit_df, fit_docs, q_df, q_docs, k=5, temp=0.15):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, sublinear_tf=True).fit(fit_docs + q_docs)
    Xf = vec.transform(fit_docs); Xq = vec.transform(q_docs)
    M = np.zeros((len(q_df), len(classes)), np.float32)
    fit_q = fit_df.question_id.values; fit_y = fit_df.root_code.map(c2i).values
    for i, q in enumerate(q_df.question_id.values):
        idx = np.where(fit_q == q)[0]
        if len(idx) == 0:
            continue
        sims = cosine_similarity(Xq[i], Xf[idx]).ravel()
        order = np.argsort(-sims)[:k]; w = np.exp(sims[order] / temp); w /= w.sum()
        for j, ww in zip(order, w):
            M[i, fit_y[idx[j]]] += ww
    return M


kd_tr = [clean(x) for x in tr.ocr]; kd_te = [clean(x) for x in te.ocr]
K_tr = np.zeros((len(tr), len(classes)), np.float32)
for trn, va in folds:
    K_tr[va] = knn_member(tr.iloc[trn], [kd_tr[i] for i in trn], tr.iloc[va], [kd_tr[i] for i in va])
K_te = sum(knn_member(tr.iloc[trn], [kd_tr[i] for i in trn], te, kd_te) for trn, _ in folds) / len(folds)  # bagged like OOF
cov = (K_tr.sum(1) > 0)
print("same-question kNN (OCR text): OOF MAP@3 %.4f (coverage %.3f; on covered rows %.4f)" % (
    map3(y, top3_from_proba(K_tr + 1e-6 * oof_q, classes)), cov.mean(), map3(y[cov], [t for t, c in zip(top3_from_proba(K_tr + 1e-6 * oof_q, classes), cov) if c])))
np.save(mdir / "knn_ocr_train.npy", K_tr + 1e-6 * oof_q); np.save(mdir / "knn_ocr_test.npy", K_te + 1e-6 * P_te_q)


# ---- (question, student answer) memory
def ans_key(f):
    """Normalised answer; numeric answers keyed by value so 1/2 == 0.5 == 0,50."""
    from answers import _num
    n = norm_answer(f)
    if not n or n in ("?", "none"):
        return None
    v = _num(n)
    return f"num:{v:.6g}" if v is not None else n


A_tr = np.zeros((len(tr), len(classes)), np.float32)
tr["akey"] = tr.ocr_final.map(ans_key); te["akey"] = te.ocr_final.map(ans_key)
for trn, va in folds:
    mem = {}
    for r in tr.iloc[trn].itertuples():
        if r.akey: mem.setdefault((r.question_id, r.akey), []).append(c2i[r.root_code])
    for i in va:
        r = tr.iloc[i]; hits = mem.get((r.question_id, r.akey)) if r.akey else None
        if hits:
            for h in hits: A_tr[i, h] += 1.0 / len(hits)
# test: bag over the five fold-memories (4/5 of train each) so the test signal has the same coverage/strength as the OOF signal
A_te = np.zeros((len(te), len(classes)), np.float32)
for trn, _ in folds:
    mem = {}
    for r in tr.iloc[trn].itertuples():
        if r.akey: mem.setdefault((r.question_id, r.akey), []).append(c2i[r.root_code])
    for i, r in enumerate(te.itertuples()):
        hits = mem.get((r.question_id, r.akey)) if r.akey else None
        if hits:
            for h in hits: A_te[i, h] += 1.0 / len(hits) / len(folds)
cov = A_tr.sum(1) > 0
print("(question, OCR answer) memory: OOF coverage %.3f | top-1 acc on covered rows %.3f | test coverage %.3f" % (
    cov.mean(), (A_tr[cov].argmax(1) == y_idx[cov]).mean() if cov.any() else float("nan"), (A_te.sum(1) > 0).mean()))
np.save(mdir / "qamem_train.npy", A_tr + 1e-6 * oof_q); np.save(mdir / "qamem_test.npy", A_te + 1e-6 * P_te_q)

# ---- extra gate features: does the key appear anywhere in the OCR text / in the last 3 lines; length cues
def key_hits(ocr, key):
    lines = [re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip() for l in str(ocr).splitlines() if l.strip()]
    lv = [answers_match(l, key) for l in lines]
    return (max([2 * (v == 2) + (v == 1) for v in lv], default=0) > 0, any(v == 2 for v in lv[-3:]), len(lines), len(str(ocr)))


def gate_frame(df, lvl, B):
    hits = [key_hits(o, k) for o, k in zip(df.ocr, df.correct_answer)]
    return pd.DataFrame({"trace_id": df.trace_id, "text": df.ocr, "final": df.ocr_final, "p_match": np.nan, "head_pnone": B[:, none_i],
                         "gf_key_anywhere": [float(h[0]) for h in hits], "gf_key_last3": [float(h[1]) for h in hits],
                         "gf_nlines": [min(h[2], 30) / 30 for h in hits], "gf_len": [min(h[3], 1500) / 1500 for h in hits],
                         "gf_grade": (df.grade.values - 4) / 8.0})


G_tr = gate_frame(tr, lvl_tr, B_tr); G_te = gate_frame(te, lvl_te, B_te)
print("key anywhere in OCR: train rate %.3f (P(correct|hit) %.3f, P(correct|miss) %.3f) | test rate %.3f" % (
    G_tr.gf_key_anywhere.mean(), fac[G_tr.gf_key_anywhere.values > 0].mean(), fac[G_tr.gf_key_anywhere.values == 0].mean(), G_te.gf_key_anywhere.mean()))
# the extra gf_* features lowered nested OOF (0.591 vs 0.595): keep the simple gate (symbolic levels + baseline P(NONE) + prior P(NONE))
keep = ["trace_id", "text", "final", "p_match", "head_pnone"]
G_tr[keep].to_csv(mdir / "reader_train.csv", index=False); G_te[keep].to_csv(mdir / "reader_test.csv", index=False)
print("members written to", mdir)
