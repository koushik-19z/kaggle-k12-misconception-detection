"""Text diagnoser: LoRA sequence classifier (76 root codes) on question + key + transcript + answer-check + candidate codes.

Noise-matched: every training row appears with its GOLD transcript and its MACHINE transcript (results/reader_oof_all.csv, from a reader
that never saw the row); OOF predictions are made on the machine transcript (what test looks like). 5 shared folds (src/common.make_folds,
seed 42); test = average of the 5 fold models on results/reader_test.csv (same models that produced the OOF -> the stack's weights transfer).
Optional stage 0 (--pseudo results/teacher_label.csv): a LoRA pass on teacher-labelled unlabelled rows (soft labels) before each fold's
gold training. Fold-aware: the fold-k model only sees pseudo rows with efold == k, whose teacher exemplars excluded train fold k, so no
held-out label reaches the OOF through the teacher (teacher_label.py assigns efold).

  python dgx/diag_cls.py --model Qwen/Qwen3-8B --tag diag_q8b
  python dgx/diag_cls.py --model Qwen/Qwen3-8B --tag diag_q8b_ps --pseudo results/teacher_label.csv --pseudo-text reader
  python dgx/diag_cls.py --model <tiny local model> --smoke 16 --folds 0                       # CPU dry run
Outputs: members/<tag>_train.npy (OOF probs, machine transcripts), members/<tag>_test.npy, results/<tag>_train_gold.npy, results/<tag>_report.json
"""
from __future__ import annotations

import argparse, json, math, pathlib, re, sys, time
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import map3, top3_from_proba, make_folds, Priors  # noqa: E402
from answers import answers_match  # noqa: E402

MATCH_TXT = {0: "no", 1: "same value but different form", 2: "yes"}


def build_text(r, transcript: str, match_level: int, cands: list[str], tax_names: dict) -> str:
    cand_txt = "; ".join(f"{c} = {tax_names.get(c, '')}" for c in cands)
    return (f"Grade {r.grade} | Topic: {r.topic_name}\nQuestion: {str(r.question_text)[:600]}\nAnswer key: {r.correct_answer}\n"
            f"Student's working:\n{str(transcript)[:1500]}\nFinal answer matches key: {MATCH_TXT[match_level]}\n"
            f"Codes seen on this question or topic: {cand_txt}\nRoot misconception code:")


def last_line(t: str) -> str:
    lines = [l for l in str(t).splitlines() if l.strip() and not l.strip().startswith(("FINAL", "MATCH"))]
    return re.sub(r"^\s*L\d+\s*\|\s*", "", lines[-1]).strip() if lines else ""


def match_level(text, key, final=None) -> int:
    if isinstance(final, str) and final.strip():
        return answers_match(final, key)
    return answers_match(last_line(text), key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--members", default=str(ROOT / "members"))
    ap.add_argument("--adapters", default=str(ROOT / "adapters"))
    ap.add_argument("--tag", default="diag_q8b")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--pseudo", default=None, help="teacher_label.csv (unlabelled rows) for stage-0 pre-training")
    ap.add_argument("--pseudo-text", default="reader", choices=["reader", "teacher"], help="input transcript for pseudo rows")
    ap.add_argument("--pseudo-epochs", type=int, default=1)
    ap.add_argument("--pseudo-max", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--no-machine", action="store_true", help="train on gold transcripts only (OOF is still scored on machine text)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from peft import LoraConfig, get_peft_model, PeftModel
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if device == "cuda" else torch.float32
    out, mem = pathlib.Path(a.out), pathlib.Path(a.members); out.mkdir(parents=True, exist_ok=True); mem.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(f"{a.data}/train.csv"); test = pd.read_csv(f"{a.data}/test.csv"); tax = pd.read_csv(f"{a.data}/taxonomy_v1.csv")
    tax_names = dict(zip(tax.id, tax["name"])); tax_names["NONE"] = "no major misconception"
    classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; K = len(classes)
    folds = make_folds(train, 5, 42); fold = np.zeros(len(train), int)
    for k, (_, va) in enumerate(folds):
        fold[va] = k
    # machine transcripts: rows the reader processed (n_lines is always set; an empty transcript stays as "" instead of being dropped)
    machine = None
    if (out / "reader_oof_all.csv").exists():
        machine = pd.read_csv(out / "reader_oof_all.csv").dropna(subset=["n_lines"]).set_index("trace_id")
        machine["text"] = machine["text"].fillna("")
        print(f"machine transcripts: {len(machine)} of {len(train)} train rows", flush=True)
    reader_test = pd.read_csv(out / "reader_test.csv").set_index("trace_id") if (out / "reader_test.csv").exists() else None
    if reader_test is not None:
        reader_test["text"] = reader_test["text"].fillna("")

    def cands_for(df_fit, rows):
        pr = Priors(classes, 8, 16).fit(df_fit); PQ, _ = pr.predict(rows); res = []
        by_q = df_fit.groupby("question_id").root_code.apply(list).to_dict()
        for i, r in enumerate(rows.itertuples()):
            c = [classes[j] for j in np.argsort(-PQ[i])[:8]]
            for x in by_q.get(r.question_id, []):
                if x not in c: c.append(x)
            res.append(c[:14])
        return res

    def cands_train(rows, n_inner=5):
        """Candidates for training rows built without the row itself (inner folds), as they are for OOF and test rows: otherwise the
        true code is always in a training row's list (often as the appended tail) but only ~92% of the time at inference."""
        from sklearn.model_selection import KFold
        res = [None] * len(rows)
        for itr, iva in KFold(min(n_inner, len(rows)), shuffle=True, random_state=0).split(np.arange(len(rows))):
            for j, c in zip(iva, cands_for(rows.iloc[itr], rows.iloc[iva])):
                res[j] = c
        return res

    n_fallback = [0]

    def text_of(r, src, cands):
        """src: 'gold' | 'machine' | 'test' -> model input for row r. Machine/test rows the reader missed get an empty working (never
        the gold transcript: OOF must look like test)."""
        if src == "gold":
            return build_text(r, r.transcription_steps, match_level(r.transcription_steps, r.correct_answer), cands, tax_names)
        tab = machine if src == "machine" else reader_test
        if tab is not None and r.trace_id in tab.index:
            m = tab.loc[r.trace_id]
            return build_text(r, m["text"], match_level(m["text"], r.correct_answer, m.get("final")), cands, tax_names)
        n_fallback[0] += src == "machine"
        return build_text(r, "", 0, cands, tax_names)

    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    @torch.no_grad()
    def predict(model, texts, bs=8):
        model.eval(); P = []
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=a.max_len).to(device)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
                lg = model(**enc).logits.float()
            P.append(torch.softmax(lg, -1).cpu().numpy())
        return np.concatenate(P) if P else np.zeros((0, K), np.float32)

    def new_model(init_adapter=None):
        model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=K, dtype=dtype, attn_implementation="sdpa")
        model.config.pad_token_id = tok.pad_token_id; model.to(device)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
        if init_adapter:
            model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        else:
            cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="SEQ_CLS",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], modules_to_save=["score"])
            model = get_peft_model(model, cfg)
        for n, p in model.named_parameters():
            if p.requires_grad: p.data = p.data.float()
        return model

    def fit(model, ex, epochs, tag):
        """ex: list of (text, target) with target an int class or a K-vector of soft labels."""
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and "score" in n]
        lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "score" not in n]
        opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr}, {"params": head_params, "lr": a.head_lr}], weight_decay=0.01)
        steps = max(1, math.ceil(len(ex) / (a.bs * a.ga)) * epochs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
        t1 = time.time(); step = 0
        for ep in range(epochs):
            model.train(); order = rng.permutation(len(ex)); losses = []
            for bi in range(0, len(order), a.bs):
                batch = [ex[j] for j in order[bi:bi + a.bs]]
                enc = tok([b[0] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=a.max_len).to(device)
                T = np.zeros((len(batch), K), np.float32)
                for i, (_, y) in enumerate(batch):
                    if isinstance(y, (int, np.integer)):
                        T[i] = 0.1 / K; T[i, y] += 0.9            # label smoothing 0.1
                    else:
                        T[i] = y
                T = torch.tensor(T, device=device)
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
                    lg = model(**enc).logits.float()
                loss = -(T * torch.log_softmax(lg, -1)).sum(-1).mean() / a.ga
                if not torch.isfinite(loss):
                    opt.zero_grad(set_to_none=True); continue
                loss.backward(); losses.append(loss.item() * a.ga)
                if ((bi // a.bs) + 1) % a.ga == 0 or bi + a.bs >= len(order):
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
                    if step % 20 == 0 or a.smoke:
                        print(f"[{tag}] ep {ep} step {step}/{steps} loss {np.mean(losses[-20 * a.ga:]):.3f} | "
                              f"{(time.time() - t1) / max(1, (ep * len(order) + bi + a.bs)):.2f} s/sample", flush=True)
            print(f"[{tag}] epoch {ep + 1} loss {np.mean(losses) if losses else float('nan'):.3f} | {(time.time() - t1) / 60:.1f} min", flush=True)
        model.gradient_checkpointing_disable()
        return model

    # ---- stage 0 (optional): teacher pseudo-labels on unlabelled rows. Fold-aware: rows with efold == k were labelled by a teacher whose
    #      exemplars excluded train fold k, and only those rows pre-train the fold-k model -> fold k's labels never reach its OOF.
    pseudo = None
    if a.pseudo:
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from teacher_label import probs_matrix
        ps = pd.read_csv(a.pseudo)
        unl = pd.read_csv(f"{a.data}/unlabelled.csv").set_index("trace_id")
        ps = ps[ps.trace_id.isin(unl.index)].reset_index(drop=True)
        if a.pseudo_max: ps = ps.sample(min(a.pseudo_max, len(ps)), random_state=a.seed).reset_index(drop=True)
        rt = pd.read_csv(out / "reader_unlabelled.csv").set_index("trace_id") if (out / "reader_unlabelled.csv").exists() else None
        pseudo = (ps, probs_matrix(ps, classes), unl.loc[ps.trace_id].reset_index(), rt)
        print(f"[{a.tag}] pseudo rows {len(ps)} | per efold {np.bincount(ps.efold, minlength=5).tolist()} | reader transcripts: {rt is not None}", flush=True)

    def stage0(k, fit_rows):
        """LoRA pass on the pseudo rows of efold k; returns the adapter dir (cached) or None."""
        if pseudo is None:
            return None
        pdir = pathlib.Path(a.adapters) / f"{a.tag}_pseudo_f{k}"
        if (pdir / "adapter_config.json").exists() and not a.smoke:
            return str(pdir)
        ps, P, rows, rt = pseudo
        sel = np.where(ps.efold.values == k)[0]
        if a.smoke: sel = sel[:a.smoke]
        cands = cands_for(fit_rows, rows.iloc[sel]); ex = []
        for i, r, c in zip(sel, rows.iloc[sel].itertuples(), cands):
            if a.pseudo_text == "reader" and rt is not None and r.trace_id in rt.index:
                t, f = rt.loc[r.trace_id, "text"], rt.loc[r.trace_id, "final"]
            else:
                t, f = ps.t_text[i], ps.t_final[i]
            ex.append((build_text(r, t, match_level(t, r.correct_answer, f if isinstance(f, str) else None), c, tax_names), P[i]))
        print(f"[{a.tag}] stage 0 fold {k}: {len(ex)} pseudo rows", flush=True)
        model = fit(new_model(), ex, a.pseudo_epochs, f"{a.tag}_pseudo_f{k}")
        pdir.mkdir(parents=True, exist_ok=True); model.save_pretrained(str(pdir)); del model
        if device == "cuda": torch.cuda.empty_cache()
        return str(pdir)

    # ---- stage 1: per-fold training on gold + machine copies; OOF on machine transcripts; test on reader_test
    oof = np.zeros((len(train), K), np.float32); oof_gold = np.zeros_like(oof); P_te = np.zeros((len(test), K), np.float32); done = []
    for k in a.folds:
        fit_rows, va_rows = train[fold != k], train[fold == k]
        if a.smoke: fit_rows, va_rows = fit_rows.head(a.smoke), va_rows.head(8)
        cands_fit = cands_train(fit_rows)
        ex = []
        for r, c in zip(fit_rows.itertuples(), cands_fit):
            ex.append((text_of(r, "gold", c), c2i[r.root_code]))
            if machine is not None and r.trace_id in machine.index and not a.no_machine:
                ex.append((text_of(r, "machine", c), c2i[r.root_code]))
        model = fit(new_model(stage0(k, fit_rows)), ex, a.epochs, f"{a.tag}_f{k}")
        cv = cands_for(fit_rows, va_rows)
        oof_gold[va_rows.index] = predict(model, [text_of(r, "gold", c) for r, c in zip(va_rows.itertuples(), cv)])
        oof[va_rows.index] = predict(model, [text_of(r, "machine", c) for r, c in zip(va_rows.itertuples(), cv)])
        te_rows = test.head(8) if a.smoke else test
        ct = cands_for(fit_rows, te_rows)
        P_te[:len(te_rows)] += predict(model, [text_of(r, "test", c) for r, c in zip(te_rows.itertuples(), ct)]) / len(a.folds)
        y = va_rows.root_code.values
        print(f"[{a.tag}] fold {k}: MAP@3 gold {map3(y, top3_from_proba(oof_gold[va_rows.index], classes)):.4f} | "
              f"machine {map3(y, top3_from_proba(oof[va_rows.index], classes)):.4f}", flush=True)
        done.append(k); del model
        if device == "cuda": torch.cuda.empty_cache()
    m = np.isin(fold, done)
    if a.smoke:
        m &= oof.sum(1) > 0
    fac = train.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
    t3 = top3_from_proba(oof, classes); y = train.root_code.values
    mach_cov = float(np.mean([t in machine.index for t in train.trace_id])) if machine is not None else 0.0
    rep = dict(tag=a.tag, model=a.model, folds=done, pseudo=a.pseudo, n=int(m.sum()), oof_machine_coverage=mach_cov, oof_empty_fallbacks=n_fallback[0],
               map3_gold=map3(y[m], top3_from_proba(oof_gold[m], classes)), map3_machine=map3(y[m], [t3[i] for i in np.where(m)[0]]),
               map3_machine_wrong_rows=map3(y[m & ~fac], [t3[i] for i in np.where(m & ~fac)[0]]) if (m & ~fac).any() else None,
               test_reader_coverage=float(np.mean([t in reader_test.index for t in test.trace_id])) if reader_test is not None else 0.0)
    print("[OOF]", json.dumps(rep), flush=True); json.dump(rep, open(out / f"{a.tag}_report.json", "w"), indent=1)
    np.save(out / f"{a.tag}_train_gold.npy", oof_gold)
    if sorted(done) == [0, 1, 2, 3, 4] and not a.smoke and mach_cov >= 0.99:
        np.save(mem / f"{a.tag}_train.npy", oof); np.save(mem / f"{a.tag}_test.npy", P_te)
        print(f"[{a.tag}] members written: {mem}/{a.tag}_train.npy / _test.npy", flush=True)
    else:
        np.save(out / f"{a.tag}_train_partial.npy", oof); np.save(out / f"{a.tag}_test_partial.npy", P_te)
        why = f"folds {done}" if sorted(done) != [0, 1, 2, 3, 4] or a.smoke else f"machine transcripts cover only {mach_cov:.1%} of train rows"
        print(f"[{a.tag}] not written to members/ ({why}): OOF would not be test-like", flush=True)


if __name__ == "__main__":
    main()
