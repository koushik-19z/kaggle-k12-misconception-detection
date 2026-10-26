"""Pick the final submission for MANUAL upload: the candidate set with the highest nested-OOF MAP@3, format-checked.

  python dgx/pick_final.py [--data data/competition_data]
Reads submissions/dgx_*/stack_report.json (archived *.prevK sets are ignored), validates each submission.csv (all 3,498 test
trace_ids once, 1-3 valid codes per row), copies the best one to submissions/FINAL_submission.csv and prints what to expect.
Nested OOF is the honest estimate of the leaderboard score (public LB = 1,000 rows: +-0.012 is noise).
"""
from __future__ import annotations

import argparse, json, pathlib, shutil, sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]


def check(sub_path, test, valid):
    sub = pd.read_csv(sub_path)
    assert list(sub.columns) == ["trace_id", "root_code"], f"columns {list(sub.columns)}"
    assert len(sub) == len(test) and sub.trace_id.is_unique and set(sub.trace_id) == set(test.trace_id), "trace_id set != test.csv"
    codes = sub.root_code.astype(str).str.split()
    assert codes.map(len).between(1, 3).all(), "each row needs 1-3 codes"
    bad = sum(c not in valid for row in codes for c in row)
    assert bad == 0, f"{bad} codes not in the taxonomy"
    return float(codes.map(lambda c: c[0] == "NONE").mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    a = ap.parse_args()
    test = pd.read_csv(f"{a.data}/test.csv"); valid = set(pd.read_csv(f"{a.data}/taxonomy_v1.csv").id) | {"NONE"}
    rows = []
    for d in sorted((ROOT / "submissions").glob("dgx_*")):
        if ".prev" in d.name or not (d / "stack_report.json").exists() or not (d / "submission.csv").exists():
            continue
        r = json.load(open(d / "stack_report.json"))
        try:
            none_share = check(d / "submission.csv", test, valid)
        except AssertionError as e:
            print(f"  {d.name}: INVALID ({e})"); continue
        rows.append((r["nested_map3"], d.name, r.get("nested_wrong_rows"), r.get("nested_correct_rows"), none_share, r["members"]))
    if not rows:
        sys.exit("no valid candidate: run dgx/run_all.sh (or the notebook) first")
    rows.sort(reverse=True)
    print(f"{'set':10s} {'nested OOF':>10s} {'wrong rows':>10s} {'NONE rows':>10s} {'top-1 NONE':>10s}  members")
    for n, name, w, c, ns, mem in rows:
        print(f"{name:10s} {n:10.4f} {w:10.4f} {c:10.4f} {ns:10.3f}  {' '.join(mem)}")
    best = rows[0]; dst = ROOT / "submissions" / "FINAL_submission.csv"
    shutil.copy(ROOT / "submissions" / best[1] / "submission.csv", dst)
    print(f"\nFINAL -> {dst}  (from {best[1]}, nested OOF {best[0]:.4f}; expect a public score within about +-0.03 of it)")
    if best[0] < 0.80:
        print("Below the 0.80 target. Next levers (docs/PLAN_DGX.md): TEACHER=1 run (stack B), a second diagnoser "
              "(DIAG=Qwen/Qwen3-14B bash dgx/run_all.sh), then re-run this script.")
    print("Upload manually: Kaggle competition page -> Submit Prediction -> FINAL_submission.csv")


if __name__ == "__main__":
    main()
