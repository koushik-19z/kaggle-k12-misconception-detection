"""Inspect the auxiliary supervision: `misconceptions` JSON findings and transcription conventions."""
import sys, json, re, pathlib
from collections import Counter
import pandas as pd

root = pathlib.Path(sys.argv[1])
tr = pd.read_csv(root / "train.csv")
rows = []
for _, r in tr.iterrows():
    try:
        f = json.loads(r.misconceptions) if isinstance(r.misconceptions, str) else []
    except Exception:
        f = []
    rows.append(f)
tr["findings"] = rows
tr["n_find"] = tr.findings.map(len)
print("findings per row:", tr.n_find.value_counts().sort_index().to_dict())
print("rows with >=1 finding but root NONE:", int(((tr.n_find > 0) & (tr.root_code == "NONE")).sum()))
print("rows with 0 findings but root != NONE:", int(((tr.n_find == 0) & (tr.root_code != "NONE")).sum()))
sev = Counter(); roots = Counter(); nonroot_major = 0; mism = 0
for f, rc in zip(tr.findings, tr.root_code):
    for x in f:
        sev[(x.get("severity"), bool(x.get("root")))] += 1
    rf = [x for x in f if x.get("root")]
    roots[len(rf)] += 1
    if rf and rf[0].get("category") != rc:
        mism += 1
print("(severity, is_root) counts:", dict(sev))
print("root flags per row:", dict(roots), "| root category != root_code:", mism)
# minor-only rows
minor_only = tr[(tr.n_find > 0) & tr.findings.map(lambda f: all(x.get("severity") == "minor" for x in f))]
print("rows whose findings are all minor:", len(minor_only), "-> root codes:", minor_only.root_code.value_counts().to_dict())
print("clean==True rows:", int(tr["clean"].astype(str).str.lower().eq("true").sum()), "| NONE rows:", int((tr.root_code == "NONE").sum()))

# explanation text samples per frequent code (useful for prompt / taxonomy grounding)
print("\n--- sample root explanations by code ---")
seen = Counter()
for f, rc in zip(tr.findings, tr.root_code):
    for x in f:
        if x.get("root") and seen[x["category"]] < 2 and x["category"] in {"ANS-01", "WOP-01", "CAL-01", "OTH-00", "FRM-01", "VIS-01", "INT-04", "EXP-04", "ANS-02", "WOP-02"}:
            seen[x["category"]] += 1
            print(f"[{x['category']}] step={x.get('step')} span={str(x.get('span'))[:60]!r}\n    {str(x.get('text'))[:260]}")

# transcription conventions
ts = tr.transcription_steps.astype(str)
print("\n--- transcription conventions ---")
print("rows with [bracket notes]: %.3f" % ts.str.contains(r"\[").mean())
tags = Counter()
for t in ts:
    for m in re.findall(r"\[([a-zA-Z ]{3,25})", t):
        tags[m.strip().lower().split(" ")[0]] += 1
print("most common bracket note first-words:", tags.most_common(15))
print("rows with 'crossed': %.3f | 'unclear'/'illegible': %.3f | 'L0' preamble: %.3f" % (
    ts.str.contains("cross", case=False).mean(), ts.str.contains("unclear|illegible", case=False).mean(), ts.str.contains(r"^L0 \|").mean()))
print("uses '|' separator rows: %.3f ; lines starting with L\\d: %.3f" % (ts.str.contains(r"L\d+ \|").mean(), ts.str.match(r"^L\d+").mean()))
print("non-ascii math symbols frequency (top):", Counter("".join(ts)).most_common(80)[-25:])
# how often does the transcription end with a 'Jawaban'/answer line?
print("rows containing 'jawab' or 'jadi': %.3f" % ts.str.contains("jawab|jadi", case=False).mean())
# question text stats
qt = tr.question_text.astype(str)
print("\nquestion_text chars:", qt.str.len().describe().round(0).to_dict(), "| contains LaTeX $: %.3f" % qt.str.contains(r"\$").mean())
print("correct_answer samples:", tr.correct_answer.astype(str).sample(12, random_state=3).tolist())
