"""Assemble the e5 classifier's fold OOF files + test predictions into stack members (textclf_e5_train.npy / textclf_e5_test.npy)."""
import sys, glob, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from common import map3, top3_from_proba

root, mdir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); srcs = [pathlib.Path(p) for p in sys.argv[3:]]
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"}); idx = {t: i for i, t in enumerate(tr.trace_id)}
M = np.zeros((len(tr), len(classes)), np.float32); seen = np.zeros(len(tr), bool)
for s in srcs:
    for p in sorted(s.glob("textclf_e5_oof_f*.npy")):
        ids = pd.read_csv(str(p).replace(".npy", "_ids.csv")).trace_id; P = np.load(p)
        for t, row in zip(ids, P):
            M[idx[t]] = row; seen[idx[t]] = True
print("OOF rows covered:", int(seen.sum()), "/", len(tr))
y = tr.root_code.values
if seen.all():
    fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
    t3 = top3_from_proba(M, classes)
    print("e5 classifier OOF MAP@3 %.4f | correct rows %.4f | wrong rows %.4f" % (map3(y, t3), map3(y[fac], [t for t, f in zip(t3, fac) if f]), map3(y[~fac], [t for t, f in zip(t3, fac) if not f])))
    np.save(mdir / "textclf_e5_train.npy", M)
tests = [p for s in srcs for p in s.glob("textclf_e5_test.npy")]
if tests:
    P = np.load(tests[-1]); ids = pd.read_csv(str(tests[-1]).replace("test.npy", "test_ids.csv")).trace_id
    assert list(ids) == list(te.trace_id); np.save(mdir / "textclf_e5_test.npy", P); print("test matrix written", P.shape)
