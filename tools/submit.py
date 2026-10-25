"""Validate and submit a submission.csv to the competition, then print the submission list.

Usage: python submit.py <submission.csv> "<message>"      (needs KAGGLE_API_TOKEN)
Refuses to submit if the file fails the format checks (3,498 unique trace_ids, 1-3 valid codes per row).
"""
import os, subprocess, sys, pathlib
import pandas as pd

assert os.environ.get("KAGGLE_API_TOKEN"), "set KAGGLE_API_TOKEN"
COMP = "misconception-detection-in-k-12-student-math-workings"
ROOT = pathlib.Path(__file__).resolve().parents[1] / "data" / "competition_data"
sub = pd.read_csv(sys.argv[1]); test = pd.read_csv(ROOT / "test.csv"); tax = pd.read_csv(ROOT / "taxonomy_v1.csv")
valid = set(tax.id) | {"NONE"}
assert list(sub.columns) == ["trace_id", "root_code"], sub.columns
assert len(sub) == len(test) and set(sub.trace_id) == set(test.trace_id), "trace_id mismatch"
codes = sub.root_code.astype(str).str.split()
assert codes.map(len).between(1, 3).all(), "each row needs 1-3 codes"
bad = codes.map(lambda c: [x for x in c if x not in valid]).map(len).sum()
assert bad == 0, f"{bad} invalid codes"
print(f"format ok: {len(sub)} rows | top-1 NONE share {codes.map(lambda c: c[0] == 'NONE').mean():.3f} | distinct top-1 codes {codes.map(lambda c: c[0]).nunique()}")
r = subprocess.run(["kaggle", "competitions", "submit", "-c", COMP, "-f", sys.argv[1], "-m", sys.argv[2]], capture_output=True, text=True)
print(r.stdout, r.stderr)
print(subprocess.run(["kaggle", "competitions", "submissions", "-c", COMP], capture_output=True, text=True).stdout)
