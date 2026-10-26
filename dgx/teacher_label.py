"""Teacher pseudo-labelling with Claude (Message Batches API, 50% price) — TRAIN-SIDE ONLY, never test.

Host rule (BRIEF.md): APIs may be used to pseudo-label the unlabelled / train data, never on test rows. This script refuses test.csv.
Per row the teacher sees the student's photo (+ the question diagram if any), the question, the answer key, the gold-labelled
workings of the SAME question from train (transcript, root code, the annotator's root explanation) and the 75-code taxonomy, and
returns JSON: transcript, final answer, does it match the key, ranked root codes with probabilities (structured outputs, codes as an enum).

  python dgx/teacher_label.py subset --per-question 40                       # pick unlabelled rows -> results/unlabelled_subset.csv
  python dgx/teacher_label.py run --mode eval  --n 300                       # dry run: builds requests, prints the cost estimate, exits
  python dgx/teacher_label.py run --mode eval  --n 300 --yes                 # spends money: submit, wait, collect -> teacher_eval.csv + report
  python dgx/teacher_label.py run --mode label --yes                         # unlabelled subset -> results/teacher_label.csv
Gate before `--mode label`: the eval report's MAP@3 on wrong-answer rows must beat the stack's nested wrong-row MAP@3 (docs/PLAN_DGX.md).
Needs ANTHROPIC_API_KEY (or an `ant auth login` profile). Resumable: batch ids live in results/teacher/<mode>_state.json.
Server-side refusal fallbacks are not accepted by the Batches API, so a refused row is recorded with stop_reason=refusal and skipped.
"""
from __future__ import annotations

import argparse, base64, hashlib, io, json, math, pathlib, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reader_lib import ROOT, load_classes, cer, gold_final  # noqa: E402
from common import map3, Priors, make_folds  # noqa: E402
from answers import answers_match  # noqa: E402

# Batch prices per 1M tokens (50% of the standard rates; cache reads also halved). Used only for the printed estimate.
PRICES = {"claude-opus-5-5": (2.00, 10.00, 0.10), "claude-sonnet-5-5": (1.00, 5.00, 0.10), "claude-haiku-5-5": (0.05, 0.25, 0.005)}
MAX_BATCH_BYTES = 180 * 1024 * 1024        # API limit is 256 MB per batch; base64 images dominate the size
MAX_BATCH_REQUESTS = 5000

SYSTEM_HEAD = """You are an expert mathematics teacher and assessment researcher for Indonesian K-12 students (grades 4-12).
You will see a phone photo of ONE student's handwritten working for one practice question, the question, the answer key, and
expert-labelled workings by other students on the same question. Your job:
1. Transcribe the working exactly as written, line by line ("L1 | ...", "L2 | ..."). Keep every mistake, never correct anything, use
   simple LaTeX for fractions/powers/roots, write crossed-out text as [crossed out: ...] and describe drawings or tables in [brackets].
2. Extract the student's final answer exactly as written ("?" if there is none) and decide whether it equals the answer key.
3. Diagnose the ROOT misconception: the earliest major error that explains the rest of the working, as one code of the taxonomy below,
   or NONE when the working is correct or has only minor slips (notation, imprecision) that do not change the reasoning or the result.
   A correct final answer usually means NONE, but not always (e.g. a correct answer reached by an invalid method). A wrong final answer
   almost never means NONE. Use the expert-labelled workings of the same question as calibration: the experts' conventions decide close
   calls between neighbouring codes (e.g. WOP-01 vs ANS-01).
Return ranked_codes with 1 to 5 distinct codes, most likely first, with probabilities that sum to at most 1.

TAXONOMY (id | name | nature | grade band | description):
"""


def taxonomy_text(data_dir) -> str:
    tax = pd.read_csv(f"{data_dir}/taxonomy_v1.csv")
    lines = [f"{r.id} | {r['name']} | {r.nature} | {r.grade_band} | {str(r.description).strip()}" for _, r in tax.iterrows()]
    lines.append("NONE | No major misconception | - | 4-12 | The working is fully correct, or has only minor slips (notation, imprecision) "
                 "that do not change the reasoning or the result.")
    return SYSTEM_HEAD + "\n".join(lines)


def schema(classes) -> dict:
    return {"type": "object", "additionalProperties": False,
            "required": ["transcript", "final_answer", "final_answer_matches_key", "evidence", "ranked_codes"],
            "properties": {
                "transcript": {"type": "string"},
                "final_answer": {"type": "string"},
                "final_answer_matches_key": {"type": "boolean"},
                "evidence": {"type": "string", "description": "one or two sentences: the step where the root error happens and why"},
                "ranked_codes": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["code", "probability"],
                                                             "properties": {"code": {"type": "string", "enum": list(classes)},
                                                                            "probability": {"type": "number"}}}}}}


def root_explanation(m) -> str:
    try:
        f = json.loads(m) if isinstance(m, str) else []
    except Exception:
        f = []
    for x in f:
        if x.get("root"):
            return str(x.get("explanation", ""))[:300]
    return ""


def encode_image(path, max_side=1024) -> str:
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BICUBIC)
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def question_block(r, ex: pd.DataFrame, tax_names: dict, max_ex=6) -> str:
    s = (f"QUESTION (grade {r.grade}, topic: {r.topic_name})\n{str(r.question_text)[:1500]}\nAnswer key: {r.correct_answer}\n\n")
    if len(ex):
        cnt = ex.root_code.value_counts()
        s += "Root codes the experts gave on this question: " + ", ".join(f"{c} ({tax_names.get(c, '')}) x{n}" for c, n in cnt.items()) + "\n\n"
        for i, e in enumerate(ex.head(max_ex).itertuples(), 1):
            s += (f"--- Expert-labelled working {i} ---\n{str(e.transcription_steps).strip()[:900]}\n"
                  f"Final answer correct: {str(e.final_answer_correct)} | ROOT: {e.root_code} ({tax_names.get(e.root_code, '')})\n")
            expl = root_explanation(e.misconceptions)
            if expl:
                s += f"Why: {expl}\n"
        s += "\n"
    else:
        s += "No expert-labelled workings exist for this question.\n\n"
    return s


def build_request(r, cid, ex, tax_names, sys_text, schema_, data_dir, img_split, model, effort, max_tokens):
    content = []
    qi = getattr(r, "question_image_file", None)
    if isinstance(qi, str) and qi and (pathlib.Path(data_dir) / "images" / "questions" / qi).exists():
        content.append({"type": "text", "text": "Question diagram:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": encode_image(pathlib.Path(data_dir) / "images" / "questions" / qi)}})
    content.append({"type": "text", "text": question_block(r, ex, tax_names), "cache_control": {"type": "ephemeral"}})
    content.append({"type": "text", "text": "The student's working to diagnose:"})
    content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": encode_image(pathlib.Path(data_dir) / "images" / img_split / r.image_file)}})
    content.append({"type": "text", "text": "Transcribe, extract the final answer, check it against the key, and diagnose the root misconception."})
    return {"custom_id": cid, "params": {
        "model": model, "max_tokens": max_tokens,
        "thinking": {"type": "adaptive"}, "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema_}},
        "system": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": content}]}}


def custom_id(mode, trace_id) -> str:
    """Stable per row (not per position), so a changed selection never re-attaches old answers to other rows."""
    return f"{mode}-" + hashlib.sha1(str(trace_id).encode()).hexdigest()[:32]


def _ahash(path, n=16) -> np.ndarray:
    from PIL import Image, ImageOps
    g = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("L").resize((n, n), Image.BILINEAR), dtype=np.float32)
    return (g > g.mean()).ravel()


def test_duplicates(rows, test, data_dir, max_bits=8) -> set:
    """Unlabelled rows whose photo is byte-identical or near-identical (average hash) to a test photo of the same question."""
    root = pathlib.Path(data_dir) / "images"
    tq = {q: d for q, d in test.groupby("question_id")}; dup = set(); cache = {}
    for r in rows.itertuples():
        d = tq.get(r.question_id)
        if d is None:
            continue
        pu = root / "unlabelled" / r.image_file; mu = hashlib.md5(pu.read_bytes()).hexdigest(); hu = _ahash(pu)
        for f in d.image_file:
            if f not in cache:
                pt = root / "test" / f
                cache[f] = (hashlib.md5(pt.read_bytes()).hexdigest(), _ahash(pt)) if pt.exists() else (None, None)
            mt, ht = cache[f]
            if mt is not None and (mt == mu or (max_bits >= 0 and int((ht != hu).sum()) <= max_bits)):
                dup.add(r.trace_id); break
    return dup


# ----------------------------------------------------------------------------- row selection
def select_unlabelled(unl: pd.DataFrame, test: pd.DataFrame, per_q: int, seed=42) -> pd.DataFrame:
    """Up to per_q rows for every question that appears in test (identical copy in kernels/pack_images_v2/pack_images_v2.py)."""
    qs = set(test.question_id)
    u = unl[unl.question_id.isin(qs)]
    return u.sample(frac=1.0, random_state=seed).groupby("question_id").head(per_q).sort_values(["question_id", "trace_id"]).reset_index(drop=True)


def eval_rows(train: pd.DataFrame, n: int, seed=0) -> pd.DataFrame:
    """Random train rows (the answer-correct / wrong mix follows train: about 34% / 66%)."""
    return train.sample(min(n, len(train)), random_state=seed).sort_values(["question_id", "trace_id"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- batches
def chunk_requests(reqs):
    out, cur, size = [], [], 0
    for q in reqs:
        b = len(json.dumps(q))
        if cur and (size + b > MAX_BATCH_BYTES or len(cur) >= MAX_BATCH_REQUESTS):
            out.append(cur); cur, size = [], 0
        cur.append(q); size += b
    if cur:
        out.append(cur)
    return out


def estimate(reqs, model, out_tokens=2500) -> dict:
    p_in, p_out, p_cache = PRICES.get(model, PRICES["claude-opus-5-5"])
    sys_tok = len(reqs[0]["params"]["system"][0]["text"]) / 3.5 if reqs else 0
    n_img = sum(sum(1 for c in q["params"]["messages"][0]["content"] if c["type"] == "image") for q in reqs)
    txt = sum(sum(len(c.get("text", "")) for c in q["params"]["messages"][0]["content"] if c["type"] == "text") for q in reqs) / 3.5
    img_tok = n_img * 1400          # <= 1024 px long side: about w*h/750 tokens
    lo = (sys_tok * len(reqs) * p_cache + (txt + img_tok) * p_in + out_tokens * len(reqs) * p_out) / 1e6
    hi = ((sys_tok * len(reqs) + txt + img_tok) * p_in + 2 * out_tokens * len(reqs) * p_out) / 1e6
    return dict(requests=len(reqs), system_tokens=int(sys_tok), images=n_img, usd_low=round(lo, 2), usd_high=round(hi, 2))


def run_batches(client, reqs, ids, state_path, poll=60, retry=()):
    """ids: custom_id -> [trace_id, efold] of the requests; stored in the state so every result keeps the efold it was generated under."""
    state = json.load(open(state_path)) if state_path.exists() else {"batches": [], "ids": {}}
    state.setdefault("ids", {})
    submitted = {c for b in state["batches"] for c in b["custom_ids"]} - set(retry)
    todo = [q for q in reqs if q["custom_id"] not in submitted]
    for part in chunk_requests(todo):
        b = client.messages.batches.create(requests=part)
        state["batches"].append({"id": b.id, "custom_ids": [q["custom_id"] for q in part]})
        state["ids"].update({q["custom_id"]: ids[q["custom_id"]] for q in part})
        json.dump(state, open(state_path, "w"), indent=1)
        print(f"  submitted batch {b.id} ({len(part)} requests)", flush=True)
    while True:
        st = [client.messages.batches.retrieve(b["id"]) for b in state["batches"]]
        pending = [s for s in st if s.processing_status != "ended"]
        print(f"  batches ended {len(st) - len(pending)}/{len(st)} | processing {sum(s.request_counts.processing for s in st)} | "
              f"succeeded {sum(s.request_counts.succeeded for s in st)} | errored {sum(s.request_counts.errored for s in st)}", flush=True)
        if not pending:
            return state
        time.sleep(poll)


def collect(client, state, classes) -> dict:
    """Newest batch first: a retried row keeps its newest parsable answer (an older one only fills in when the newer is unusable)."""
    res = {}
    for b in reversed(state["batches"]):
        for r in client.messages.batches.results(b["id"]):
            rec = {"type": r.result.type}
            if r.result.type == "succeeded":
                msg = r.result.message
                rec.update(stop_reason=msg.stop_reason, text=next((x.text for x in msg.content if x.type == "text"), ""),
                           usage=dict(input=msg.usage.input_tokens, output=msg.usage.output_tokens,
                                      cache_read=getattr(msg.usage, "cache_read_input_tokens", 0) or 0,
                                      cache_write=getattr(msg.usage, "cache_creation_input_tokens", 0) or 0))
            elif r.result.type == "errored":
                rec.update(error=str(getattr(r.result, "error", ""))[:300])
            old = res.get(r.custom_id)      # results arrive in any order: key by custom_id
            if old is None or (parse(old, classes) is None and parse(rec, classes) is not None):
                res[r.custom_id] = rec
    return res


def parse(rec, classes) -> dict | None:
    if rec.get("type") != "succeeded" or rec.get("stop_reason") in ("refusal", "max_tokens") or not rec.get("text"):
        return None
    try:
        d = json.loads(rec["text"])
    except json.JSONDecodeError:
        return None
    probs = {}
    for x in d.get("ranked_codes", []):
        c, p = x.get("code"), float(x.get("probability", 0) or 0)
        if c in classes and c not in probs:
            probs[c] = max(p, 1e-3)
    if not probs:
        return None
    s = sum(probs.values())
    if s > 1:
        probs = {c: p / s for c, p in probs.items()}
    return dict(t_text=d.get("transcript", ""), t_final=d.get("final_answer", ""), t_match=bool(d.get("final_answer_matches_key", False)),
                t_evidence=d.get("evidence", ""), t_codes=" ".join(sorted(probs, key=lambda c: -probs[c])[:3]), t_probs=json.dumps(probs))


def probs_matrix(df, classes, floor=0.002) -> np.ndarray:
    """Teacher probabilities -> 76-column rows; unnamed codes share the leftover mass with a small floor."""
    c2i = {c: i for i, c in enumerate(classes)}; P = np.full((len(df), len(classes)), floor)
    for i, s in enumerate(df.t_probs):
        for c, p in json.loads(s).items():
            P[i, c2i[c]] = max(P[i, c2i[c]], p)
    return P / P.sum(1, keepdims=True)


def report_eval(df, train, classes, out):
    tr = train.set_index("trace_id")
    d = df.join(tr[["root_code", "final_answer_correct", "transcription_steps", "correct_answer", "topic_name", "grade"]], on="trace_id").reset_index(drop=True)
    fac = d.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
    top = [s.split() for s in d.t_codes]
    # out-of-fold question prior on the same rows (what the stack already has without the teacher; same exemplar exclusion)
    prior_top = []
    for k in sorted(d.efold.unique()):
        pr = Priors(classes, 8, 16).fit(train[train.fold != k])
        PQ, _ = pr.predict(d[d.efold == k])
        prior_top += list(zip(d.index[d.efold == k], [[classes[j] for j in np.argsort(-row)[:3]] for row in PQ]))
    prior_top = [t for _, t in sorted(prior_top)]
    y = d.root_code.values
    rep = dict(n=len(d), teacher_map3=map3(y, top), teacher_top1=float(np.mean([t[0] == yy for t, yy in zip(top, y)])),
               teacher_map3_wrong_rows=map3(y[~fac], [t for t, f in zip(top, fac) if not f]),
               teacher_map3_correct_rows=map3(y[fac], [t for t, f in zip(top, fac) if f]),
               loo_prior_map3=map3(y, prior_top), loo_prior_map3_wrong_rows=map3(y[~fac], [t for t, f in zip(prior_top, fac) if not f]),
               match_acc=float((d.t_match.values == fac).mean()),
               sym_exact_acc=float(np.mean([(answers_match(f, k) == 2) == c for f, k, c in zip(d.t_final.fillna(""), d.correct_answer, fac)])),
               cer_mean=float(np.mean([cer(t, g) for t, g in zip(d.t_text, d.transcription_steps)])),
               final_exact_vs_gold=float(np.mean([answers_match(t, gold_final(g)) == 2 for t, g in zip(d.t_final.fillna(""), d.transcription_steps)])))
    print(json.dumps(rep, indent=1)); json.dump(rep, open(out / "teacher_eval_report.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subset", "run"])
    ap.add_argument("--mode", default="eval", choices=["eval", "label"])
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--n", type=int, default=300, help="eval: number of train rows")
    ap.add_argument("--per-question", type=int, default=40, help="subset: unlabelled rows per test question")
    ap.add_argument("--limit", type=int, default=0, help="label: cap on rows (0 = whole subset)")
    ap.add_argument("--yes", action="store_true", help="actually submit (spends money)")
    ap.add_argument("--retry-failed", action="store_true", help="resubmit rows whose previous result was errored / expired / unparsable")
    ap.add_argument("--dup-bits", type=int, default=8, help="label: max average-hash distance (of 256 bits) counted as a test duplicate; -1 = exact bytes only")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); tdir = out / "teacher"; tdir.mkdir(exist_ok=True)
    classes = load_classes(a.data)
    train = pd.read_csv(f"{a.data}/train.csv"); test = pd.read_csv(f"{a.data}/test.csv")
    if a.cmd == "subset":
        unl = pd.read_csv(f"{a.data}/unlabelled.csv")
        sub = select_unlabelled(unl, test, a.per_question)
        sub[["trace_id", "question_id", "image_file"]].to_csv(out / "unlabelled_subset.csv", index=False)
        print(f"unlabelled subset: {len(sub)} rows over {sub.question_id.nunique()} questions "
              f"(test questions covered: {test.question_id.isin(set(sub.question_id)).mean():.3f} of test rows)")
        return
    tax = pd.read_csv(f"{a.data}/taxonomy_v1.csv"); tax_names = dict(zip(tax.id, tax["name"])); tax_names["NONE"] = "no major misconception"
    sys_text = taxonomy_text(a.data); schema_ = schema(classes)
    if a.mode == "eval":
        rows, split = eval_rows(train, a.n), "train"
    else:
        sub = pd.read_csv(out / "unlabelled_subset.csv")
        unl = pd.read_csv(f"{a.data}/unlabelled.csv")
        rows, split = unl[unl.trace_id.isin(set(sub.trace_id))].sort_values(["question_id", "trace_id"]).reset_index(drop=True), "unlabelled"
        if a.limit:
            rows = rows.head(a.limit)
    assert split != "test"                                        # never send test rows to an API (competition rule)
    have = [(pathlib.Path(a.data) / "images" / split / f).exists() for f in rows.image_file]
    if not all(have):
        print(f"skipping {len(have) - sum(have)} rows whose image is missing"); rows = rows[np.array(have)].reset_index(drop=True)
    # Fold-aware exemplars: a row with efold = k only sees exemplars from train folds != k. Eval rows use their own train fold; unlabelled
    # rows are spread over the 5 folds within each question. diag_cls.py / members.py use a pseudo row only for the fold-k models when
    # efold == k, so no held-out train label reaches an OOF prediction through the teacher.
    fold = np.zeros(len(train), int)
    for k, (_, va) in enumerate(make_folds(train, 5, 42)):
        fold[va] = k
    train = train.assign(fold=fold)
    if a.mode == "eval":
        rows["efold"] = rows.trace_id.map(dict(zip(train.trace_id, train.fold))).values
    else:
        rows["efold"] = rows.groupby("question_id").cumcount().values % 5
    if a.mode == "label":
        dup = test_duplicates(rows, test, a.data, a.dup_bits)
        if dup:
            print(f"excluding {len(dup)} unlabelled rows whose photo duplicates a test photo (never send test content to an API)")
            if len(dup) > 0.05 * len(rows):
                print(f"WARNING: {len(dup) / len(rows):.0%} of the subset flagged - inspect a few pairs; --dup-bits {a.dup_bits} may be too loose")
            rows = rows[~rows.trace_id.isin(dup)].reset_index(drop=True)
    by_q = {q: d for q, d in train.groupby("question_id")}
    reqs, ids = [], {}
    for r in rows.itertuples():
        ex = by_q.get(r.question_id, train.iloc[:0])
        ex = ex[(ex.fold != r.efold) & (ex.trace_id != r.trace_id)]
        cid = custom_id(a.mode, r.trace_id); ids[cid] = [r.trace_id, int(r.efold)]
        reqs.append(build_request(r, cid, ex, tax_names, sys_text, schema_, a.data, split, a.model, a.effort, a.max_tokens))
    assert len(ids) == len(reqs), "duplicate trace_id in the row set"
    est = estimate(reqs, a.model)
    print(f"[teacher {a.mode}] model {a.model} effort {a.effort} | {json.dumps(est)}", flush=True)
    json.dump(ids, open(tdir / f"{a.mode}_ids.json", "w"))
    if not a.yes:
        print("dry run only: re-run with --yes to submit (this spends money on the Anthropic API)"); return
    import anthropic
    client = anthropic.Anthropic()
    retry = []
    if a.retry_failed and (tdir / f"{a.mode}_raw.jsonl").exists():
        prev = [json.loads(l) for l in open(tdir / f"{a.mode}_raw.jsonl")]
        retry = [r["custom_id"] for r in prev if parse(r, classes) is None and r.get("stop_reason") != "refusal"]
        print(f"retrying {len(retry)} failed rows", flush=True)
    state = run_batches(client, reqs, ids, tdir / f"{a.mode}_state.json", retry=retry)
    known = {**state["ids"], **{c: v for c, v in ids.items() if c not in state["ids"]}}
    res = {c: r for c, r in collect(client, state, classes).items() if c in ids}       # only the rows of this run's selection
    with open(tdir / f"{a.mode}_raw.jsonl", "w") as f:
        for cid, rec in res.items():
            f.write(json.dumps({"custom_id": cid, "trace_id": known[cid][0], "efold": known[cid][1], **rec}) + "\n")
    recs = []
    for cid, rec in res.items():
        p = parse(rec, classes)
        if p:
            recs.append(dict(trace_id=known[cid][0], efold=known[cid][1], **p))    # efold the answer was generated under
    df = pd.DataFrame(recs)
    u = [r["usage"] for r in res.values() if "usage" in r]
    print(f"[teacher {a.mode}] parsed {len(df)}/{len(reqs)} | refusals {sum(r.get('stop_reason') == 'refusal' for r in res.values())} | "
          f"errored {sum(r['type'] == 'errored' for r in res.values())} | tokens in {sum(x['input'] for x in u)} out {sum(x['output'] for x in u)} "
          f"cache_read {sum(x['cache_read'] for x in u)}", flush=True)
    if not len(df):
        return
    df = df.merge(rows[["trace_id", "question_id"]], on="trace_id")
    df.to_csv(out / f"teacher_{a.mode}.csv", index=False)
    if a.mode == "eval":
        report_eval(df, train, classes, out)


if __name__ == "__main__":
    main()
