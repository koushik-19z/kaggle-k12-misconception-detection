"""How do test / unlabelled questions overlap with train? Where would pseudo-labels help?"""
import sys, pathlib
import pandas as pd

root = pathlib.Path(sys.argv[1])
tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); un = pd.read_csv(root / "unlabelled.csv")
qtr, qte, qun = set(tr.question_id), set(te.question_id), set(un.question_id)
print("questions: train %d test %d unlabelled %d | all %d" % (len(qtr), len(qte), len(qun), len(qtr | qte | qun)))
print("test rows with question in train: %.3f | in unlabelled: %.3f | in neither: %.3f" % (
    te.question_id.isin(qtr).mean(), te.question_id.isin(qun).mean(), (~te.question_id.isin(qtr | qun)).mean()))
print("test questions not in train: %d (rows %d)" % (len(qte - qtr), (~te.question_id.isin(qtr)).sum()))
print("unlabelled questions also in test: %d / %d ; unlabelled rows whose question is in test: %.3f" % (
    len(qun & qte), len(qun), un.question_id.isin(qte).mean()))
print("unlabelled questions not in train: %d" % len(qun - qtr))
# per-grade / topic coverage of unlabelled
print("\nunlabelled grade dist:", un.grade.value_counts().sort_index().to_dict())
print("test grade dist:      ", te.grade.value_counts().sort_index().to_dict())
tt = te.topic_name.value_counts(); ut = un.topic_name.value_counts()
cov = pd.DataFrame({"test_rows": tt, "unl_rows": ut}).fillna(0).astype(int).sort_values("test_rows", ascending=False)
print("\ntopic coverage (test rows vs unlabelled rows), top 25:")
print(cov.head(25).to_string())
print("\ntest topics with ZERO unlabelled rows:", int((cov.unl_rows == 0).sum()), "topics,", int(cov[cov.unl_rows == 0].test_rows.sum()), "test rows")
# train rows per test question: how many test rows have >=3 same-question train examples
cnt = tr.question_id.value_counts()
k = te.question_id.map(cnt).fillna(0)
print("\ntest rows by #same-question train examples:", k.clip(upper=6).astype(int).value_counts().sort_index().to_dict())
# how many test rows share a question with a train row that is NONE / not NONE
none_q = set(tr[tr.root_code == "NONE"].question_id); err_q = set(tr[tr.root_code != "NONE"].question_id)
print("test rows whose question has a NONE example in train: %.3f ; has an error example: %.3f" % (
    te.question_id.isin(none_q).mean(), te.question_id.isin(err_q).mean()))
