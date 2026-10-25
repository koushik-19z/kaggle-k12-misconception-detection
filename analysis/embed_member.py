"""CPU sentence-embedding member: multilingual-e5-base embeddings of (question || OCR working) -> per-fold logistic regression + within-question kNN.
Usage: python embed_member.py <competition_data_dir> <public_out_dir> <members_dir> [model_id]
"""
import sys, re, pathlib, time
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import map3, top3_from_proba, make_folds

root, pub, mdir = (pathlib.Path(a) for a in sys.argv[1:4]); model_id = sys.argv[4] if len(sys.argv) > 4 else "intfloat/multilingual-e5-base"
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; y = tr.root_code.values; y_idx = tr.root_code.map(c2i).values
ocr_tr = pd.read_csv(pub / "ocr_train_qwen3.5-9b.csv").set_index("trace_id")["ocr"].fillna(""); ocr_te = pd.read_csv(pub / "ocr_test_qwen3.5-9b.csv").set_index("trace_id")["ocr"].fillna("")


def clean(t):
    return re.sub(r"\s+", " ", re.sub(r"^\s*L\d+\s*\|\s*", "", str(t), flags=re.M)).strip()


texts_tr = [f"query: {str(r.question_text)[:300]} || kunci {r.correct_answer} || {clean(ocr_tr.get(r.trace_id, ''))[:900]}" for r in tr.itertuples()]
texts_te = [f"query: {str(r.question_text)[:300]} || kunci {r.correct_answer} || {clean(ocr_te.get(r.trace_id, ''))[:900]}" for r in te.itertuples()]
cache = mdir / f"emb_{model_id.split('/')[-1]}.npz"
if cache.exists():
    z = np.load(cache); E_tr, E_te = z["tr"], z["te"]
else:
    from transformers import AutoTokenizer, AutoModel
    tok = AutoTokenizer.from_pretrained(model_id); model = AutoModel.from_pretrained(model_id).eval()
    torch.set_num_threads(max(4, torch.get_num_threads()))

    @torch.no_grad()
    def embed(texts, bs=16):
        out = []; t0 = time.time()
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=384, return_tensors="pt")
            h = model(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1); out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
            if (i // bs) % 20 == 0:
                print(f"  {i + bs}/{len(texts)} {(time.time() - t0) / (i + bs):.2f} s/text", flush=True)
        return np.vstack(out)
    E_tr = embed(texts_tr); E_te = embed(texts_te); np.savez(cache, tr=E_tr, te=E_te)
print("embeddings", E_tr.shape, E_te.shape, flush=True)
folds = make_folds(tr, 5, 42)
# (a) logistic regression on embeddings (+ question one-hot via prior-free approach: just embeddings)
P_tr = np.zeros((len(tr), len(classes)), np.float32)
for trn, va in folds:
    clf = LogisticRegression(C=4.0, max_iter=3000).fit(E_tr[trn], y[trn]); P_tr[np.ix_(va, [c2i[c] for c in clf.classes_])] = clf.predict_proba(E_tr[va])
clf = LogisticRegression(C=4.0, max_iter=3000).fit(E_tr, y); P_te = np.zeros((len(te), len(classes)), np.float32); P_te[:, [c2i[c] for c in clf.classes_]] = clf.predict_proba(E_te)
print("embedding LR: OOF MAP@3 %.4f" % map3(y, top3_from_proba(P_tr, classes)))
np.save(mdir / "emb_lr_train.npy", P_tr); np.save(mdir / "emb_lr_test.npy", P_te)
# (b) within-question kNN by cosine
def knn(E_fit, df_fit, E_q, df_q, k=5, temp=0.05):
    M = np.zeros((len(df_q), len(classes)), np.float32); fq = df_fit.question_id.values; fy = df_fit.root_code.map(c2i).values
    for i, q in enumerate(df_q.question_id.values):
        idx = np.where(fq == q)[0]
        if not len(idx): continue
        s = E_fit[idx] @ E_q[i]; o = np.argsort(-s)[:k]; w = np.exp((s[o] - s[o].max()) / temp); w /= w.sum()
        for j, ww in zip(o, w): M[i, fy[idx[j]]] += ww
    return M
K_tr = np.zeros((len(tr), len(classes)), np.float32)
for trn, va in folds:
    K_tr[va] = knn(E_tr[trn], tr.iloc[trn], E_tr[va], tr.iloc[va])
K_te = knn(E_tr, tr, E_te, te)
print("embedding same-question kNN: OOF MAP@3 %.4f" % map3(y, top3_from_proba(K_tr + 1e-6 * P_tr, classes)))
np.save(mdir / "emb_knn_train.npy", K_tr + 1e-6 * P_tr); np.save(mdir / "emb_knn_test.npy", K_te + 1e-6 * P_te)
