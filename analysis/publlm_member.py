"""Member from the public baseline's Qwen3.5-9B rerank letter-probabilities (image + OCR, top-8 candidates) -> 76-col matrices."""
import sys, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import map3, top3_from_proba

root, pub, mdir = (pathlib.Path(a) for a in sys.argv[1:4])
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}


def to_matrix(df_llm, ids):
    d = df_llm.set_index("trace_id"); M = np.zeros((len(ids), len(classes)), np.float32)
    for i, t in enumerate(ids):
        if t in d.index:
            for c, p in zip(str(d.loc[t, "cands"]).split(), [float(x) for x in str(d.loc[t, "probs"]).split()]):
                if c in c2i: M[i, c2i[c]] = p
    return M


L_tr = to_matrix(pd.read_csv(pub / "llm_train_qwen3.5-9b.csv"), tr.trace_id); L_te = to_matrix(pd.read_csv(pub / "llm_test_qwen3.5-9b.csv"), te.trace_id)
y = tr.root_code.values
fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
cov = L_tr.sum(1) > 0
t3 = top3_from_proba(L_tr + 1e-6, classes)
print("public 9B rerank member: coverage train %.3f test %.3f | OOF MAP@3 %.4f | wrong rows %.4f | correct rows %.4f" % (
    cov.mean(), (L_te.sum(1) > 0).mean(), map3(y, t3), map3(y[~fac], [t for t, f in zip(t3, fac) if not f]), map3(y[fac], [t for t, f in zip(t3, fac) if f])))
np.save(mdir / "publlm_train.npy", L_tr + 1e-6); np.save(mdir / "publlm_test.npy", L_te + 1e-6)
