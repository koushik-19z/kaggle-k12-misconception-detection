"""Quick EDA of the competition CSVs (no images)."""
import sys, json, re, pathlib
import pandas as pd, numpy as np

root = pathlib.Path(sys.argv[1])
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv")
tax = pd.read_csv(root / "taxonomy_v1.csv"); un = pd.read_csv(root / "unlabelled.csv")
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 120)

print("train", tr.shape, "test", te.shape, "unlabelled", un.shape, "tax", tax.shape)
print("\ncolumns train:", list(tr.columns)); print("columns test:", list(te.columns)); print("columns unl:", list(un.columns))
print("\ntaxonomy columns:", list(tax.columns))
print(tax.head(3).to_string())

vc = tr.root_code.value_counts()
print("\nroot_code distribution (n classes = %d):" % len(vc))
print(vc.to_string())
print("\nsingletons:", (vc == 1).sum(), "| codes with <=3:", (vc <= 3).sum())
print("NONE share:", round((tr.root_code == "NONE").mean(), 3))
print("taxonomy codes not in train:", sorted(set(tax[tax.columns[0]]) - set(tr.root_code)))

print("\nfinal_answer_correct:", tr.final_answer_correct.value_counts(dropna=False).to_dict())
print("clean:", tr["clean"].value_counts(dropna=False).to_dict())
print("P(NONE | final_answer_correct):")
print(pd.crosstab(tr.final_answer_correct, tr.root_code == "NONE", normalize="index").round(3))
print("root_code when final answer correct but not NONE:")
print(tr[(tr.final_answer_correct == True) & (tr.root_code != "NONE")].root_code.value_counts().head(10).to_string())

print("\nquestions: train %d unique, test %d unique, test q in train: %.3f (rows), unlabelled q unique %d" % (
    tr.question_id.nunique(), te.question_id.nunique(), te.question_id.isin(tr.question_id).mean(), un.question_id.nunique()))
print("rows per question in train: ", tr.question_id.value_counts().describe().round(2).to_dict())
print("rows per question in test:  ", te.question_id.value_counts().describe().round(2).to_dict())
print("rows per question in unlabelled:", un.question_id.value_counts().describe().round(1).to_dict())
print("\ngrade dist train:", tr.grade.value_counts().sort_index().to_dict())
print("grade dist test: ", te.grade.value_counts().sort_index().to_dict())
print("topics: train %d, test %d" % (tr.topic_name.nunique(), te.topic_name.nunique()))
print("question_image_file present: train %.3f test %.3f unl %.3f" % (tr.question_image_file.notna().mean(), te.question_image_file.notna().mean(), un.question_image_file.notna().mean()))

# per-question label entropy / how peaked
g = tr.groupby("question_id").root_code.agg(lambda s: s.value_counts(normalize=True).iloc[0])
print("\nmean top-1 share of majority code within question (train):", round(g.mean(), 3))
# oracle: if we knew per-question train distribution, MAP@3 on train itself (leaky upper bound of prior)
# transcription examples
print("\n--- 3 examples ---")
for _, r in tr.sample(3, random_state=1).iterrows():
    print("Q:", str(r.question_text)[:300]); print("KEY:", r.correct_answer); print("GRADE", r.grade, "TOPIC", r.topic_name)
    print("TRANSCRIPTION:\n", str(r.transcription_steps)[:700]); print("ROOT:", r.root_code, "| fac:", r.final_answer_correct, "| clean:", r["clean"])
    print("MISC:", str(r.misconceptions)[:600]); print("-" * 80)
# misconceptions JSON structure
m = json.loads(tr.misconceptions.iloc[0]) if isinstance(tr.misconceptions.iloc[0], str) else None
print("misconceptions json example:", json.dumps(m, ensure_ascii=False)[:800])
lens = tr.transcription_steps.astype(str).str.len()
print("\ntranscription length chars: ", lens.describe().round(0).to_dict())
print("n lines: ", tr.transcription_steps.astype(str).str.count(r"L\d+\s*\|").describe().round(1).to_dict())
