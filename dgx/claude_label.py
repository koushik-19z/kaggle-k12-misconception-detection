"""Label student workings with Claude (Message Batches API) to grow the training set beyond the 1,500 gold rows.

Pilot on held-out train rows first (measures label quality against gold), then run on the unlabelled pool.
Never run on test (rules forbid hand/oracle labelling of test).

  python dgx/claude_label.py submit  --split train --fold 0 --out runs/claude_pilot   # 300 held-out gold rows
  python dgx/claude_label.py collect --out runs/claude_pilot                          # -> labels.csv (+ MAP@3 if gold)
  python dgx/claude_label.py submit  --split unlabelled --out runs/claude_unl --chunk 1500
"""
import argparse, base64, io, json, os, sys, time

import pandas as pd
import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vlm_data import DATA, load_frames, load_image, image_paths, build_hints, hint_text
from common import make_folds, map3

MODEL = "claude-opus-5-5"


def b64_jpeg(path, max_side):
    im = load_image(path, max_side)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def system_prompt(tax, ref, classes):
    lines = ["You diagnose Indonesian K-12 students' handwritten maths working.",
             "Read the photo, transcribe it line by line (L1 | ..., L2 | ...), check the final answer against the key, "
             "find the FIRST major error and give the ROOT misconception code from the taxonomy below. Use NONE when the "
             "working has no major misconception (a correct answer with sound working, or only minor slips).",
             "Follow the annotation conventions shown in the examples: they are the gold standard you are matched against.",
             "", "## Taxonomy (id | name | description | nature | default severity)"]
    for r in tax.itertuples():
        note = f" ({r.severity_note})" if isinstance(r.severity_note, str) else ""
        lines.append(f"{r.id} | {r.name} | {r.description} | {r.nature} | {r.default_severity}{note}")
    lines.append("NONE | no major misconception | — | — | —")
    lines += ["", "## Annotated examples (one or two per code)"]
    ex = pd.concat([g.sample(min(len(g), 2 if c == "NONE" else 1), random_state=0) for c, g in ref.groupby("root_code")])
    for r in ex.itertuples():
        mis = ""
        try:
            m = [x for x in json.loads(r.misconceptions) if x.get("root")]
            if m:
                mis = f"\nRoot error at {m[0].get('step')}: \"{m[0].get('span')}\" — {m[0].get('text')}"
        except Exception:
            pass
        lines.append(f"### Example (grade {r.grade}, {r.topic_name})\nQuestion: {r.question_text}\nAnswer key: {r.correct_answer}\n"
                     f"Transcription:\n{r.transcription_steps}\nFinal answer correct: {r.final_answer_correct}{mis}\nROOT: {r.root_code}")
    return "\n".join(lines)


def schema(classes):
    return {"type": "object", "additionalProperties": False,
            "required": ["transcription", "final_answer_correct", "first_error", "root_code", "second_code", "third_code"],
            "properties": {"transcription": {"type": "string"},
                           "final_answer_correct": {"type": "boolean"},
                           "first_error": {"type": "string"},
                           "root_code": {"type": "string", "enum": classes},
                           "second_code": {"type": "string", "enum": classes},
                           "third_code": {"type": "string", "enum": classes}}}


def build_requests(rows, split, sysp, by_q, by_t, names, classes, exclude_self, model, effort):
    for r in rows.itertuples():
        content = []
        paths = image_paths(r, split)
        content.append({"type": "text", "text": "Student working:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_jpeg(paths[0], 1024)}})
        if len(paths) > 1:
            content.append({"type": "text", "text": "Question diagram:"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_jpeg(paths[1], 640)}})
        content.append({"type": "text", "text": (
            f"Grade {r.grade} | Topic: {r.topic_name}\nQuestion: {r.question_text}\nAnswer key: {r.correct_answer}\n"
            f"{hint_text(r, by_q, by_t, names, exclude_self=exclude_self)}\n"
            "Return the transcription, whether the final answer is correct, the first major error (step + short "
            "explanation, or 'none'), the ROOT code, and your second and third most likely codes (distinct).")})
        yield Request(custom_id=r.trace_id, params=MessageCreateParamsNonStreaming(
            model=model, max_tokens=8000,
            system=[{"type": "text", "text": sysp, "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema(classes)}},
            messages=[{"role": "user", "content": content}]))


def cmd_submit(a):
    tr, te, tax, classes, names = load_frames()
    if a.split == "train":
        va = make_folds(tr, 5, 42)[a.fold][1]
        rows, ref = tr.iloc[va], tr.drop(tr.index[va])
    else:
        rows = pd.read_csv(f"{DATA}/unlabelled.csv"); ref = tr
        rows = rows[rows.image_file.map(lambda f: os.path.exists(f"{DATA}/images/unlabelled/{f}"))]
    if a.limit:
        rows = rows.iloc[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    state_p = f"{a.out}/state.json"
    state = json.load(open(state_p)) if os.path.exists(state_p) else {"batches": [], "submitted": []}
    rows = rows[~rows.trace_id.isin(set(state["submitted"]))]
    by_q, by_t = build_hints(ref)
    sysp = system_prompt(tax, ref, classes)
    open(f"{a.out}/system_prompt.txt", "w").write(sysp)
    client = anthropic.Anthropic()
    print("rows", len(rows), "system tokens",
          client.messages.count_tokens(model=a.model, system=sysp, messages=[{"role": "user", "content": "x"}]).input_tokens, flush=True)
    reqs = build_requests(rows, a.split, sysp, by_q, by_t, names, classes, a.split == "train", a.model, a.effort)
    chunk = []
    for i, rq in enumerate(reqs, 1):
        chunk.append(rq)
        if len(chunk) == a.chunk or i == len(rows):
            b = client.messages.batches.create(requests=chunk)
            state["batches"].append(b.id); state["submitted"] += [c["custom_id"] for c in chunk]
            json.dump(state | {"split": a.split, "model": a.model}, open(state_p, "w"))
            print("batch", b.id, len(chunk), "total", len(state["submitted"]), flush=True)
            chunk = []


def cmd_collect(a):
    state = json.load(open(f"{a.out}/state.json"))
    client = anthropic.Anthropic()
    while a.wait:
        st = [client.messages.batches.retrieve(b) for b in state["batches"]]
        if all(s.processing_status == "ended" for s in st):
            break
        print(time.strftime("%H:%M"), sum(s.request_counts.processing for s in st), "processing", flush=True); time.sleep(120)
    out, usage = [], {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
    for b in state["batches"]:
        for r in client.messages.batches.results(b):
            if r.result.type != "succeeded":
                out.append({"trace_id": r.custom_id, "status": r.result.type}); continue
            m = r.result.message; u = m.usage
            usage["input"] += u.input_tokens; usage["output"] += u.output_tokens
            usage["cache_read"] += u.cache_read_input_tokens or 0; usage["cache_write"] += u.cache_creation_input_tokens or 0
            text = next((x.text for x in m.content if x.type == "text"), "")
            try:
                out.append({"trace_id": r.custom_id, "status": m.stop_reason, **json.loads(text)})
            except Exception:
                out.append({"trace_id": r.custom_id, "status": "bad_json"})
    df = pd.DataFrame(out); df.to_csv(f"{a.out}/labels.csv", index=False)
    print("rows", len(df), df.status.value_counts().to_dict(), "usage", usage)
    if state.get("split") == "train":
        tr = load_frames()[0].set_index("trace_id")
        ok = df[df.root_code.notna()]
        y = list(tr.loc[ok.trace_id, "root_code"])
        top3 = [[r.root_code, r.second_code, r.third_code] for r in ok.itertuples()]
        fac = tr.loc[ok.trace_id, "final_answer_correct"].astype(str).str.lower().isin(["true", "1"]).values
        rep = {"n": len(ok), "map3": map3(y, top3), "top1": float((ok.root_code.values == y).mean()),
               "answer_acc": float((ok.final_answer_correct.values == fac).mean()), "usage": usage}
        print(rep); json.dump(rep, open(f"{a.out}/report.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["submit", "collect"])
    p.add_argument("--split", default="train", choices=["train", "unlabelled"])
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--effort", default="medium")
    p.add_argument("--chunk", type=int, default=1500)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    cmd_submit(a) if a.cmd == "submit" else cmd_collect(a)
