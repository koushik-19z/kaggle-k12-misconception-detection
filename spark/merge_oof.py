"""Merge the three reader OOF files into reader_oof_all.csv + head_train.npy (softmax probs, train order).

  python merge_oof.py --data /path/competition_data --out results
"""
import argparse, pathlib, sys
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import map3, top3_from_proba  # noqa: E402
from answers import answers_match  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
ap.add_argument("--out", default=str(ROOT / "results"))
a = ap.parse_args()
out = pathlib.Path(a.out)
train = pd.read_csv(f"{a.data}/train.csv"); tax = pd.read_csv(f"{a.data}/taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"})
parts, heads = [], {}
for k in range(3):
    c = out / f"reader_oof_rf{k}.csv"; h = out / f"head_oof_rf{k}.npy"
    if not c.exists():
        print("missing", c); continue
    d = pd.read_csv(c); parts.append(d)
    if h.exists():
        H = np.load(h)
        for t, row in zip(d.trace_id, H):
            heads[t] = row
all_df = pd.concat(parts).drop_duplicates("trace_id")
print("reader OOF rows:", len(all_df), "of", len(train))
all_df.set_index("trace_id").reindex(train.trace_id).reset_index().to_csv(out / "reader_oof_all.csv", index=False)
if heads:
    H = np.stack([heads.get(t, np.zeros(len(classes), np.float32)) for t in train.trace_id]).astype(np.float64)
    P = np.exp(H - H.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    np.save(out / "head_train.npy", P.astype(np.float32))
    print("head OOF MAP@3 %.4f" % map3(train.root_code, top3_from_proba(P, classes)))
m = all_df.set_index("trace_id").reindex(train.trace_id)
fac = train.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
sym = np.array([answers_match(f, k) for f, k in zip(m["final"].fillna(""), train.correct_answer)])
ok = m["text"].notna().values
print("reader OOF: MATCH-flag acc %.3f | p_match>0.5 acc %.3f | symbolic exact acc %.3f (on %d rows)" % (
    ((m.match_flag == "YES").values[ok] == fac[ok]).mean(), ((m.p_match > 0.5).values[ok] == fac[ok]).mean(), ((sym == 2)[ok] == fac[ok]).mean(), ok.sum()))
