"""Prompt construction for the diagnoser members: candidate sets, same-question exemplars, option lists, parsing of outputs.

Designed to be bundled into a single Kaggle script (no intra-package imports): expects the names CLASSES, TAX (code -> (name, description))
to be provided by the caller via `set_taxonomy`.
"""
from __future__ import annotations

import json, re
import numpy as np, pandas as pd

CLASSES: list[str] = []
C2I: dict = {}
TAX: dict = {}
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def set_taxonomy(tax_df: pd.DataFrame, classes: list[str]):
    global CLASSES, C2I, TAX
    CLASSES = list(classes); C2I = {c: i for i, c in enumerate(CLASSES)}
    TAX = {r.id: (str(r["name"]), str(r.description)) for _, r in tax_df.iterrows()}
    TAX["NONE"] = ("No major misconception", "The method and the final answer are correct (only minor notation slips, if any).")


def candidate_list(prior_row: np.ndarray, same_question_codes, k: int = 12) -> list[str]:
    """prior top-k non-NONE codes + codes seen for the same question + NONE last."""
    cands = [CLASSES[j] for j in np.argsort(-prior_row) if CLASSES[j] != "NONE"][:k]
    for c in same_question_codes:
        if c not in cands and c != "NONE":
            cands.append(c)
    return cands + ["NONE"]


def root_explanation(misc_json: str, max_chars: int = 160) -> str:
    try:
        f = json.loads(misc_json); root = [x for x in f if x.get("root")]
        return str(root[0].get("text", ""))[:max_chars] if root else ""
    except Exception:
        return ""


def exemplar_block(ex_rows: pd.DataFrame, max_chars: int = 450, max_n: int = 4) -> str:
    if ex_rows is None or not len(ex_rows):
        return ""
    out = "\nOther students' workings on the SAME question, with the expert's root diagnosis:\n"
    for e in ex_rows.head(max_n).itertuples():
        expl = root_explanation(getattr(e, "misconceptions", "") or "")
        out += f"[example] root = {e.root_code}{(' - ' + expl) if expl else ''}\n{str(e.transcription_steps)[:max_chars]}\n"
    return out


SYS = ("You are an experienced Indonesian K-12 mathematics teacher. You diagnose the ROOT misconception in a student's handwritten working: "
       "the wrong idea or wrong procedure that the rest of the working follows from (not necessarily the first slip written). "
       "Minor notation issues that do not change the result are NOT a root. If the method and final answer are correct, the root is NONE.")

TEMPLATE_REASON = """Question: {q}
Answer key: {key}
{fewshot}
This student's working (line-by-line transcription{note}):
{work}
{answer_line}
Candidate root codes for this question (choose from these; NONE if the working is correct):
{options}

First solve the question yourself briefly, compare with the student's steps line by line, find the FIRST step whose idea or procedure is wrong and decide whether that error drives the final result. Then output exactly one line:
FINAL: CODE1, CODE2, CODE3
with your best guess first and two alternatives (codes from the list above)."""

TEMPLATE_LETTER = """Question: {q}
Answer key: {key}
{fewshot}
This student's working (line-by-line transcription{note}):
{work}
{answer_line}
Options (choose the ROOT misconception; choose NONE only if the method and final answer are correct):
{options}

Answer with the single letter of the best option only."""


def build_prompt_text(r, work: str, note: str, ex_rows, cands: list[str], mode: str, answer_line: str = "") -> str:
    """mode 'reason' -> free-text with FINAL: codes; mode 'letter' -> lettered options, single-letter answer."""
    if mode == "letter":
        opts = "\n".join(f"{LETTERS[i]}. {c}: {TAX[c][0]} - {TAX[c][1][:110]}" for i, c in enumerate(cands))
        t = TEMPLATE_LETTER
    else:
        opts = "\n".join(f"{c}: {TAX[c][0]} - {TAX[c][1][:120]}" for c in cands)
        t = TEMPLATE_REASON
    return SYS + "\n\n" + t.format(q=str(r.question_text)[:700], key=r.correct_answer, fewshot=exemplar_block(ex_rows), note=note,
                                   work=str(work)[:1500], answer_line=answer_line, options=opts)


def parse_codes(text: str, max_n: int = 3) -> list[str]:
    m = re.search(r"FINAL\s*:\s*(.+)", text)
    line = m.group(1) if m else text[-200:]
    out = []
    for c in re.findall(r"\b([A-Za-z]{2,4}-\d{2}|NONE)\b", line):
        c = "Dec-" + c[-2:] if c.upper() in ("DEC-01", "DEC-02") else c.upper()
        if c in TAX and c not in out:
            out.append(c)
    return out[:max_n]


def split_think(s: str):
    m = re.search(r"<think>(.*?)</think>(.*)", s, flags=re.S)
    if m:
        return m.group(1), m.group(2)
    return (s, "") if "<think>" in s else ("", s)


def letter_token_ids(tok, n: int):
    ids = []
    for L in LETTERS[:n]:
        ids.append({t for t in (tok.convert_tokens_to_ids(L), tok.convert_tokens_to_ids("Ġ" + L)) if isinstance(t, int) and t != tok.unk_token_id})
    return ids


def option_probs(lp: dict, ids) -> np.ndarray:
    s = []
    for tids in ids:
        v = [lp[t].logprob for t in tids if t in lp]
        s.append(np.logaddexp.reduce(v) if v else -np.inf)
    s = np.array(s, dtype=float)
    floor = (s[np.isfinite(s)].min() - 2.0) if np.isfinite(s).any() else 0.0
    s = np.where(np.isfinite(s), s, floor)
    e = np.exp(s - s.max()); return e / e.sum()


def codes_to_row(codes: list[str], weights=(1.0, 0.5, 0.33)) -> np.ndarray:
    """Turn a ranked code list into a pseudo-probability row over CLASSES."""
    row = np.zeros(len(CLASSES), dtype=np.float32)
    for c, w in zip(codes, weights):
        if c in C2I:
            row[C2I[c]] = w
    return row
