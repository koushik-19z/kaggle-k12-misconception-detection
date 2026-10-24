"""Shared helpers: metric, folds, hierarchical priors, submission writer.

Used both locally (CPU analysis) and inside the Kaggle notebooks (copied in via %%writefile).
"""
from __future__ import annotations

import json
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


# ----------------------------------------------------------------------------- metric
def map3(y_true, top3) -> float:
    """MAP@3 as defined by the competition: duplicates of an already-scored code are skipped."""
    s = 0.0
    for t, preds in zip(y_true, top3):
        seen = []
        for k, p in enumerate(list(preds)[:3]):
            if p in seen:
                continue
            seen.append(p)
            if p == t:
                s += 1.0 / (k + 1)
                break
    return s / len(y_true)


def top3_from_proba(P: np.ndarray, classes) -> list[list[str]]:
    idx = np.argsort(-P, axis=1)[:, :3]
    return [[classes[j] for j in row] for row in idx]


def recall_at_k(P: np.ndarray, y_idx: np.ndarray, ks=(1, 3, 5, 8, 10, 16)) -> dict:
    rank = (np.argsort(-P, axis=1) == y_idx[:, None]).argmax(axis=1)
    return {k: float((rank < k).mean()) for k in ks}


# ----------------------------------------------------------------------------- folds
def make_folds(train: pd.DataFrame, n_folds=5, seed=42, min_count=None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds on root_code; codes rarer than n_folds are pooled into one 'RARE' stratum.

    Test shares questions with train (new students, same question bank), so plain stratified folds mirror
    the test setting: a validation row's question usually appears in the training folds.
    """
    min_count = min_count or n_folds
    vc = train["root_code"].value_counts()
    strat = train["root_code"].where(train["root_code"].map(vc) >= min_count, "RARE")
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    return list(skf.split(train, strat))


# ----------------------------------------------------------------------------- priors
class Priors:
    """Dirichlet-smoothed hierarchy: question -> topic -> global, over a fixed class list."""

    def __init__(self, classes, a_q=2.0, a_t=5.0, g_eps=0.5):
        self.classes = list(classes)
        self.c2i = {c: i for i, c in enumerate(self.classes)}
        self.K = len(self.classes)
        self.a_q, self.a_t, self.g_eps = a_q, a_t, g_eps

    def _counts(self, codes) -> np.ndarray:
        n = np.zeros(self.K)
        for c in codes:
            if c in self.c2i:
                n[self.c2i[c]] += 1
        return n

    def fit(self, df: pd.DataFrame):
        g = self._counts(df["root_code"]) + self.g_eps
        self.g = g / g.sum()
        self.topic, self.ques, self.q_topic = {}, {}, {}
        for t, d in df.groupby("topic_name"):
            n = self._counts(d["root_code"])
            self.topic[t] = (n + self.a_t * self.g) / (n.sum() + self.a_t)
        for q, d in df.groupby("question_id"):
            n = self._counts(d["root_code"])
            pt = self.topic.get(d["topic_name"].iloc[0], self.g)
            self.ques[q] = (n + self.a_q * pt) / (n.sum() + self.a_q)
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        PQ, PT = np.zeros((len(df), self.K)), np.zeros((len(df), self.K))
        for i, (q, t) in enumerate(zip(df["question_id"], df["topic_name"])):
            PT[i] = self.topic.get(t, self.g)
            PQ[i] = self.ques.get(q, PT[i])
        return PQ, PT


def oof_priors(train, folds, classes, a_q, a_t):
    K = len(classes)
    oof_q, oof_t = np.zeros((len(train), K)), np.zeros((len(train), K))
    for tr, va in folds:
        pr = Priors(classes, a_q, a_t).fit(train.iloc[tr])
        oof_q[va], oof_t[va] = pr.predict(train.iloc[va])
    return oof_q, oof_t


# ----------------------------------------------------------------------------- answers
def norm_ans(s) -> str:
    """Normalise an answer string (key or student's) for matching. Indonesian decimal comma -> dot."""
    s = str(s).lower().strip()
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(left|right|text|mathrm|displaystyle|,|;|!)", "", s)
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace(":", "/")
    s = re.sub(r"[\s\$\{\}\\]", "", s)
    s = re.sub(r"^(jadi|jawab(an)?|maka|hasil(nya)?)", "", s)
    s = re.sub(r"^[a-z]\=", "", s)
    s = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", s)  # 1.000 -> 1000 (thousands separator)
    s = s.replace(",", ".")
    return s


# ----------------------------------------------------------------------------- io
def write_submission(test: pd.DataFrame, P: np.ndarray, classes, path="submission.csv") -> pd.DataFrame:
    out = pd.DataFrame({"trace_id": test["trace_id"], "root_code": [" ".join(x) for x in top3_from_proba(P, classes)]})
    assert len(out) == len(test) and out["trace_id"].is_unique
    out.to_csv(path, index=False)
    return out


def load_taxonomy(path) -> dict:
    tax = pd.read_csv(path)
    d = {r.id: dict(name=r["name"], description=r.description, nature=r.nature, severity=r.default_severity,
                    grade_band=r.grade_band, section=r.section) for _, r in tax.iterrows()}
    d["NONE"] = dict(name="No major misconception", description="The working is fully correct, or has only minor slips "
                     "(notation, imprecision) that do not change the reasoning or the result.", nature="-", severity="-",
                     grade_band="4-12", section="-")
    return d
