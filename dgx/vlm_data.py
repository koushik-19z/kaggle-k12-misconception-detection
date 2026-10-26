"""Shared data/prompt code for the end-to-end Qwen3-VL diagnoser (DGX route).

One sample = student photo (+ question diagram if any) + question context + same-question code hint -> generated
"transcription / MATCH / ERROR / ROOT |" text, with a 76-way head read at the final "ROOT |" token.
"""
import json, os, re
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

DATA = os.environ.get("K12_DATA", os.path.expanduser("~/Desktop/competitions/k12-misconception/data/competition_data"))
SYSTEM = ("You are an expert Indonesian K-12 mathematics teacher. Read the student's handwritten working in the photo, "
          "transcribe it line by line, check the final answer against the key, find the first major error and name the "
          "ROOT misconception code from the taxonomy (or NONE when there is no major misconception).")
MAX_SIDE = 1024
Q_MAX_SIDE = 640


def load_frames():
    tr = pd.read_csv(f"{DATA}/train.csv"); te = pd.read_csv(f"{DATA}/test.csv"); tax = pd.read_csv(f"{DATA}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"})
    names = dict(zip(tax.id, tax.name)); names["NONE"] = "no major misconception"
    return tr, te, tax, classes, names


def load_image(path, max_side=MAX_SIDE):
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = max_side / max(w, h)
    if s < 1:
        im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
    return im


def image_paths(row, split):
    paths = [f"{DATA}/images/{split}/{row.image_file}"]
    q = row.question_image_file
    if isinstance(q, str) and q.strip():
        qp = f"{DATA}/images/questions/{os.path.basename(q)}"
        if os.path.exists(qp):
            paths.append(qp)
    return paths


def build_hints(ref: pd.DataFrame):
    """question_id -> Counter(root_code) and topic -> Counter over the reference (labelled) rows."""
    by_q = {q: Counter(g.root_code) for q, g in ref.groupby("question_id")}
    by_t = {t: Counter(g.root_code) for t, g in ref.groupby("topic_name")}
    return by_q, by_t


def hint_text(row, by_q, by_t, names, exclude_self=False, k=8):
    cq = Counter(by_q.get(row.question_id, Counter()))
    if exclude_self and row.root_code in cq:
        cq[row.root_code] -= 1
        if cq[row.root_code] <= 0:
            del cq[row.root_code]
    ct = Counter(by_t.get(row.topic_name, Counter()))
    if exclude_self and row.root_code in ct:
        ct[row.root_code] -= 1
    lines = []
    if cq:
        lines.append("Codes other students received on this same question: " +
                     ", ".join(f"{c} x{n}" for c, n in cq.most_common()))
    cand = [c for c, _ in cq.most_common()] + [c for c, n in ct.most_common() if n > 0]
    seen, out = set(), []
    for c in cand + ["NONE"]:
        if c not in seen:
            seen.add(c); out.append(c)
    out = out[:k] if "NONE" in out[:k] else out[:k - 1] + ["NONE"]
    lines.append("Likely codes: " + "; ".join(f"{c} = {names.get(c, c)}" for c in out))
    return "\n".join(lines)


def user_text(row, hint):
    return (f"Grade {row.grade} | Topic: {row.topic_name}\n"
            f"Question: {row.question_text}\n"
            f"Answer key: {row.correct_answer}\n"
            f"{hint}\n"
            "Transcribe the student's working as 'L# | ...' lines, then 'MATCH | YES/NO', then 'ERROR | step: explanation' "
            "(or 'ERROR | none'), then 'ROOT |'.")


def target_text(row):
    steps = str(row.transcription_steps).strip()
    fac = str(row.final_answer_correct).lower() in ("true", "1")
    err = "none"
    try:
        ms = json.loads(row.misconceptions)
    except Exception:
        ms = []
    if row.root_code != "NONE":
        roots = [m for m in ms if m.get("root")] or [m for m in ms if m.get("category") == row.root_code] or ms
        if roots:
            m = roots[0]
            txt = re.sub(r"\s+", " ", str(m.get("text", ""))).strip()[:400]
            err = f"{m.get('step', '?')}: {txt}"
    return f"{steps}\nMATCH | {'YES' if fac else 'NO'}\nERROR | {err}\nROOT |"


def messages(row, split, hint, with_target):
    content = [{"type": "image", "image": load_image(p, MAX_SIDE if i == 0 else Q_MAX_SIDE)}
               for i, p in enumerate(image_paths(row, split))]
    content.append({"type": "text", "text": user_text(row, hint)})
    msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
    if with_target:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_text(row)}]})
    return msgs


def fast_patch_embed(model):
    """Qwen3-VL's patch embed is a Conv3d with stride == kernel; cuDNN conv3d is pathologically slow on GB10 (sm_121),
    ~5 s/image. Replace it with the mathematically identical matmul over flattened patches."""
    import torch
    import types
    pe = None
    for name, mod in model.named_modules():
        if name.endswith("patch_embed") and hasattr(mod, "proj"):
            pe = mod
            break
    assert pe is not None, "patch_embed not found"

    def forward(self, hidden_states):
        w = self.proj.weight  # [out, C, T, P, P]
        x = hidden_states.view(-1, w[0].numel()).to(w.dtype)
        y = x @ w.view(w.shape[0], -1).t()
        if self.proj.bias is not None:
            y = y + self.proj.bias
        return y.view(-1, self.embed_dim)

    pe.forward = types.MethodType(forward, pe)
    return model
