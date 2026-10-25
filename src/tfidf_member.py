"""TF-IDF (word + char) logistic-regression member on transcripts + question context. CPU only.

Usage: python tfidf_member.py <competition_data_dir> <members_out_dir> [--reader-oof reader_oof_all.csv --reader-test reader_test.csv]
Without reader files: OOF on GOLD transcripts only (yardstick; writes tfidf_gold_train.npy, no test matrix).
With reader files: trains per fold on gold + machine copies of the other folds, scores the held-out fold's MACHINE transcript (noise-matched OOF),
fits on all rows for test -> tfidf_train.npy / tfidf_test.npy (76 columns, class order = sorted taxonomy ids + NONE).
"""
from __future__ import annotations

import re, sys, pathlib
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import map3, top3_from_proba, make_folds
from answers import answers_match, is_comment_line


def last_line(t):
    for l in reversed([l for l in str(t).splitlines() if l.strip()]):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip(); s2 = re.sub(r"\[.*?\]", "", s).strip()
        if s2 and not is_comment_line(s2):
            return s2
    return ""


def clean(t):
    t = re.sub(r"^\s*L\d+\s*\|\s*", "", str(t), flags=re.M)
    t = re.sub(r"^(FINAL|MATCH)\s*\|.*$", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip()


def doc(r, work, match_level):
    return (f"grade{r.grade} topic {r.topic_name} || {str(r.question_text)[:400]} || key {r.correct_answer} || "
            f"match{match_level} || {clean(work)[:1500]}")


class Member:
    def __init__(self, classes):
        self.classes = classes; self.c2i = {c: i for i, c in enumerate(classes)}

    def fit(self, docs, qids, y):
        self.w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True).fit(docs)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=120000, sublinear_tf=True).fit(docs)
        self.q = OneHotEncoder(handle_unknown="ignore").fit(np.array(qids).reshape(-1, 1))
        X = self._X(docs, qids)
        self.clf = LogisticRegression(C=6.0, max_iter=3000).fit(X, y)
        return self

    def _X(self, docs, qids):
        return hstack([self.w.transform(docs), 0.7 * self.c.transform(docs), 0.8 * self.q.transform(np.array(qids).reshape(-1, 1))]).tocsr()

    def predict(self, docs, qids):
        P = np.zeros((len(docs), len(self.classes)), np.float32)
        P[:, [self.c2i[c] for c in self.clf.classes_]] = self.clf.predict_proba(self._X(docs, qids))
        return P


def main():
    root = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    args = sys.argv[3:]
    ro = pd.read_csv(args[args.index("--reader-oof") + 1]) if "--reader-oof" in args else None
    rt = pd.read_csv(args[args.index("--reader-test") + 1]) if "--reader-test" in args else None
    tr = pd.read_csv(root / "train.csv"); te = pd.read_csv(root / "test.csv"); tax = pd.read_csv(root / "taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); folds = make_folds(tr, 5, 42)
    y = tr.root_code.values
    gold_docs = [doc(r, r.transcription_steps, answers_match(last_line(r.transcription_steps), r.correct_answer)) for r in tr.itertuples()]
    qids = tr.question_id.values
    if ro is None:
        oof = np.zeros((len(tr), len(classes)), np.float32)
        for trn, va in folds:
            m = Member(classes).fit([gold_docs[i] for i in trn], qids[trn], y[trn]); oof[va] = m.predict([gold_docs[i] for i in va], qids[va])
        print(f"TF-IDF LR on GOLD transcripts: OOF MAP@3 {map3(y, top3_from_proba(oof, classes)):.4f} | top1 {np.mean([t[0] == yy for t, yy in zip(top3_from_proba(oof, classes), y)]):.3f}")
        fac = tr.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
        t3 = top3_from_proba(oof, classes)
        print(f"  on answer-correct rows {map3(y[fac], [t3[i] for i in np.where(fac)[0]]):.4f} | on wrong rows {map3(y[~fac], [t3[i] for i in np.where(~fac)[0]]):.4f}")
        np.save(out / "tfidf_gold_train.npy", oof); return
    rom = ro.set_index("trace_id")
    mach_docs = {t: doc(r, rom.loc[t, "text"], answers_match(str(rom.loc[t, "final"]), r.correct_answer)) for t, r in zip(tr.trace_id, tr.itertuples()) if t in rom.index}
    oof = np.zeros((len(tr), len(classes)), np.float32)
    for trn, va in folds:
        docs = [gold_docs[i] for i in trn] + [mach_docs[tr.trace_id[i]] for i in trn if tr.trace_id[i] in mach_docs]
        qq = list(qids[trn]) + [qids[i] for i in trn if tr.trace_id[i] in mach_docs]
        yy = list(y[trn]) + [y[i] for i in trn if tr.trace_id[i] in mach_docs]
        m = Member(classes).fit(docs, qq, yy)
        oof[va] = m.predict([mach_docs.get(tr.trace_id[i], gold_docs[i]) for i in va], qids[va])
    print(f"TF-IDF LR (gold+machine train, MACHINE OOF): MAP@3 {map3(y, top3_from_proba(oof, classes)):.4f}")
    np.save(out / "tfidf_train.npy", oof)
    if rt is not None:
        rtm = rt.set_index("trace_id")
        docs = gold_docs + list(mach_docs.values()); qq = list(qids) + [qids[i] for i in range(len(tr)) if tr.trace_id[i] in mach_docs]; yy = list(y) + [y[i] for i in range(len(tr)) if tr.trace_id[i] in mach_docs]
        m = Member(classes).fit(docs, qq, yy)
        tdocs = [doc(r, rtm.loc[r.trace_id, "text"] if r.trace_id in rtm.index else "", answers_match(str(rtm.loc[r.trace_id, "final"]) if r.trace_id in rtm.index else "", r.correct_answer)) for r in te.itertuples()]
        np.save(out / "tfidf_test.npy", m.predict(tdocs, te.question_id.values)); print("wrote tfidf_test.npy")


if __name__ == "__main__":
    main()
