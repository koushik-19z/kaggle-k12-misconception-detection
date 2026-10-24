"""Evaluate the answer matcher on gold FINAL lines vs final_answer_correct; print disagreements for iteration."""
import sys, pathlib, re
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from answers import answers_match, norm_answer

root = pathlib.Path(sys.argv[1])
tr = pd.read_csv(root / "train.csv")
art = pd.read_csv(root.parent / "artifacts" / "reader_targets.csv")
tr = tr.merge(art[["trace_id", "gold_final"]], on="trace_id")
fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
m3 = np.array([answers_match(f, k) for f, k in zip(tr.gold_final, tr.correct_answer)])
for thr, name in [(1, "value match (>=1)"), (2, "exact-form match (==2)")]:
    m = (m3 >= thr).astype(int)
    agree = m.astype(bool) == fac
    print(f"[{name}] agreement {agree.mean():.3f} | recall(correct) {m[fac].mean():.3f} | specificity(wrong) {1 - m[~fac].mean():.3f} | n {len(tr)}")
print("P(correct | match=2) %.3f | P(correct | match=1) %.3f | P(correct | match=0) %.3f | counts %s" % (
    fac[m3 == 2].mean(), fac[m3 == 1].mean() if (m3 == 1).any() else float('nan'), fac[m3 == 0].mean(), np.bincount(m3, minlength=3).tolist()))
m = (m3 >= 2).astype(int); agree = m.astype(bool) == fac
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
d = tr[~agree].copy(); d["na"] = d.gold_final.map(norm_answer); d["nb"] = d.correct_answer.map(norm_answer)
print("--- false negatives (correct but unmatched):"); print(d[fac[~agree]][["correct_answer", "gold_final", "na", "nb"]].head(int(sys.argv[2]) if len(sys.argv) > 2 else 40).to_string())
print("--- false positives (wrong but matched):"); print(d[~fac[~agree]][["correct_answer", "gold_final", "na", "nb", "root_code"]].head(25).to_string())
