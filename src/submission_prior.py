"""CPU-only submission: smoothed question->topic->global prior (a_q=8, a_t=16) fitted on all 1,500 train rows. OOF MAP@3 0.522."""
import sys, pathlib
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import Priors, write_submission, make_folds, oof_priors, map3, top3_from_proba

root = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
classes = sorted(set(tax.id) | {"NONE"})
oof_q, _ = oof_priors(tr, make_folds(tr, 5, 42), classes, 8, 16)
print("OOF MAP@3 (prior only): %.4f" % map3(tr.root_code, top3_from_proba(oof_q, classes)))
P_te, _ = Priors(classes, 8, 16).fit(tr).predict(te)
sub = write_submission(te, P_te, classes, out)
print(sub.head(3).to_string(), "\nrows", len(sub), "| top-1 NONE share %.3f" % sub.root_code.str.split().str[0].eq("NONE").mean())
