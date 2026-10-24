"""Text diagnoser: LoRA sequence classifier (76 root codes) on question + key + transcript + answer-match flag.

Noise-matched training: every training row appears with its GOLD transcript and (when results/reader_oof_all.csv exists) with its
machine transcript from the reader that never saw it. OOF predictions are made on the MACHINE transcripts (what test looks like);
test predictions use results/reader_test.csv. Folds = the shared 5-fold split (src/common.make_folds, seed 42).

  python train_diag.py --model Qwen/Qwen3-8B --folds 0 1 2 3 4 all --tag diag_q8b --data ... --out results
  python train_diag.py --model Qwen/Qwen3-0.6B --smoke 16 --folds 0 all               # CPU dry run
Outputs: results/<tag>_train.npy (OOF probs on machine transcripts; gold variant in <tag>_train_gold.npy), results/<tag>_test.npy, reports.
"""
from __future__ import annotations

import argparse, json, math, os, pathlib, re, sys, time
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import map3, top3_from_proba, make_folds, Priors  # noqa: E402
from answers import answers_match  # noqa: E402

MATCH_TXT = {0: "no", 1: "same value but different form", 2: "yes"}


def build_text(r, transcript: str, match_level: int, cands: list[str], tax_names: dict) -> str:
    cand_txt = ", ".join(f"{c} ({tax_names.get(c, '')})" for c in cands)
    return (f"Grade {r.grade} | Topic: {r.topic_name}\nQuestion: {str(r.question_text)[:600]}\nAnswer key: {r.correct_answer}\n"
            f"Student's working:\n{str(transcript)[:1500]}\nFinal answer matches key: {MATCH_TXT[match_level]}\n"
            f"Likely codes for this question: {cand_txt}\nRoot misconception code:")


def last_line(t: str) -> str:
    lines = [l for l in str(t).splitlines() if l.strip() and not l.strip().startswith(("FINAL", "MATCH"))]
    return re.sub(r"^\s*L\d+\s*\|\s*", "", lines[-1]).strip() if lines else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--adapters", default=str(ROOT / "adapters"))
    ap.add_argument("--tag", default="diag_q8b")
    ap.add_argument("--folds", nargs="+", default=["0", "1", "2", "3", "4", "all"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--no-machine", action="store_true", help="train on gold transcripts only")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if device == "cuda" else torch.float32
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(f"{a.data}/train.csv"); test = pd.read_csv(f"{a.data}/test.csv"); tax = pd.read_csv(f"{a.data}/taxonomy_v1.csv")
    tax_names = dict(zip(tax.id, tax["name"])); tax_names["NONE"] = "no major misconception"
    classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}
    folds = make_folds(train, 5, 42); fold = np.zeros(len(train), int)
    for k, (_, va) in enumerate(folds):
        fold[va] = k
    train["fold"] = fold
    # machine transcripts (reader OOF) and test transcripts
    machine = None
    p = out / "reader_oof_all.csv"
    if p.exists() and not a.no_machine:
        machine = pd.read_csv(p).set_index("trace_id")
        print("machine transcripts:", len(machine), flush=True)
    reader_test = pd.read_csv(out / "reader_test.csv").set_index("trace_id") if (out / "reader_test.csv").exists() else None

    def match_level(transcript, key, reader_row=None):
        if reader_row is not None and isinstance(reader_row.get("final", ""), str) and reader_row.get("final", ""):
            return answers_match(reader_row["final"], key)
        return answers_match(last_line(transcript), key)

    def cands_for(df_fit, rows):
        pr = Priors(classes, 8, 16).fit(df_fit); PQ, _ = pr.predict(rows)
        res = []
        for i, r in enumerate(rows.itertuples()):
            c = [classes[j] for j in np.argsort(-PQ[i]) if classes[j] != "NONE"][:8]
            for x in df_fit[df_fit.question_id == r.question_id].root_code:
                if x not in c and x != "NONE": c.append(x)
            res.append(c)
        return res

    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    def make_examples(df_fit, rows, use_machine):
        cands = cands_for(df_fit, rows); ex = []
        for r, c in zip(rows.itertuples(), cands):
            ex.append((build_text(r, r.transcription_steps, match_level(r.transcription_steps, r.correct_answer), c, tax_names), c2i[r.root_code], r.trace_id, "gold"))
            if use_machine and machine is not None and r.trace_id in machine.index:
                m = machine.loc[r.trace_id]
                ex.append((build_text(r, m["text"], match_level(m["text"], r.correct_answer, m), c, tax_names), c2i[r.root_code], r.trace_id, "machine"))
        return ex

    @torch.no_grad()
    def predict(model, texts, bs=8):
        model.eval(); P = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=a.max_len).to(device)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
                lg = model(**enc).logits.float()
            P.append(torch.softmax(lg, -1).cpu().numpy())
        return np.concatenate(P)

    def train_one(fit_rows, tag):
        model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(classes), dtype=dtype, attn_implementation="sdpa")
        model.config.pad_token_id = tok.pad_token_id; model.to(device)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
        cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="SEQ_CLS",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], modules_to_save=["score"])
        model = get_peft_model(model, cfg)
        for n, p in model.named_parameters():
            if p.requires_grad: p.data = p.data.float()
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "score" in n]
        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "score" not in n]
        opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr}, {"params": head_params, "lr": a.head_lr}], weight_decay=0.01)
        ex = make_examples(fit_rows, fit_rows, use_machine=True)
        if a.smoke: ex = ex[:a.smoke]
        steps = math.ceil(len(ex) / (a.bs * a.ga)) * a.epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
        ce = torch.nn.CrossEntropyLoss(label_smoothing=0.1); t1 = time.time(); step = 0
        for ep in range(a.epochs):
            model.train(); order = rng.permutation(len(ex)); losses = []
            for bi in range(0, len(order), a.bs):
                batch = [ex[j] for j in order[bi:bi + a.bs]]
                enc = tok([b[0] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=a.max_len).to(device)
                y = torch.tensor([b[1] for b in batch], device=device)
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
                    loss = ce(model(**enc).logits.float(), y) / a.ga
                loss.backward(); losses.append(loss.item() * a.ga)
                if ((bi // a.bs) + 1) % a.ga == 0 or bi + a.bs >= len(order):
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
                    if step % 20 == 0 or a.smoke:
                        print(f"[{tag}] ep {ep} step {step}/{steps} loss {np.mean(losses[-20 * a.ga:]):.3f} | {(time.time() - t1) / max(1, bi + a.bs):.2f} s/sample", flush=True)
            print(f"[{tag}] epoch {ep + 1} loss {np.mean(losses):.3f} | {(time.time() - t1) / 60:.1f} min", flush=True)
        model.gradient_checkpointing_disable()
        adir = pathlib.Path(a.adapters) / tag; adir.mkdir(parents=True, exist_ok=True); model.save_pretrained(str(adir))
        return model

    oof = np.zeros((len(train), len(classes)), np.float32); oof_gold = np.zeros_like(oof); done_folds = []
    for f in a.folds:
        if f == "all":
            continue
        k = int(f); fit_rows, va_rows = train[train.fold != k], train[train.fold == k]
        if a.smoke: va_rows = va_rows.head(8)
        model = train_one(fit_rows, f"{a.tag}_f{k}")
        cands = cands_for(fit_rows, va_rows)
        gold_txt = [build_text(r, r.transcription_steps, match_level(r.transcription_steps, r.correct_answer), c, tax_names) for r, c in zip(va_rows.itertuples(), cands)]
        oof_gold[va_rows.index] = predict(model, gold_txt)
        if machine is not None:
            mach_txt = [build_text(r, machine.loc[r.trace_id]["text"] if r.trace_id in machine.index else r.transcription_steps,
                                   match_level(machine.loc[r.trace_id]["text"], r.correct_answer, machine.loc[r.trace_id]) if r.trace_id in machine.index else match_level(r.transcription_steps, r.correct_answer), c, tax_names)
                        for r, c in zip(va_rows.itertuples(), cands)]
            oof[va_rows.index] = predict(model, mach_txt)
        else:
            oof[va_rows.index] = oof_gold[va_rows.index]
        y = va_rows.root_code.values
        print(f"[{a.tag}] fold {k}: MAP@3 gold {map3(y, top3_from_proba(oof_gold[va_rows.index], classes)):.4f} | machine {map3(y, top3_from_proba(oof[va_rows.index], classes)):.4f}", flush=True)
        done_folds.append(k); del model; torch.cuda.empty_cache() if device == "cuda" else None
    if done_folds:
        m = np.isin(train.fold, done_folds)
        rep = dict(tag=a.tag, model=a.model, folds=done_folds, map3_gold=map3(train.root_code[m], top3_from_proba(oof_gold[m], classes)),
                   map3_machine=map3(train.root_code[m], top3_from_proba(oof[m], classes)), n=int(m.sum()))
        print("[OOF]", json.dumps(rep), flush=True); json.dump(rep, open(out / f"{a.tag}_oof_report.json", "w"), indent=1)
        np.save(out / f"{a.tag}_train.npy", oof); np.save(out / f"{a.tag}_train_gold.npy", oof_gold)
    if "all" in a.folds:
        model = train_one(train, f"{a.tag}_all")
        rows = test if not a.smoke else test.head(8)
        cands = cands_for(train, rows)
        if reader_test is not None:
            txt = [build_text(r, reader_test.loc[r.trace_id]["text"], match_level(reader_test.loc[r.trace_id]["text"], r.correct_answer, reader_test.loc[r.trace_id]), c, tax_names)
                   for r, c in zip(rows.itertuples(), cands)]
            P = predict(model, txt)
            M = np.zeros((len(test), len(classes)), np.float32); M[:len(P)] = P
            np.save(out / f"{a.tag}_test.npy", M); print(f"[{a.tag}] test probs written ({len(P)} rows)", flush=True)
        else:
            print("reader_test.csv not found: skipping test predictions (run infer_reader.py first)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
