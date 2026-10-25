# BUNDLE: common, answers, prompts
# Text diagnoser (GPU T4 x2): LoRA + 76-way head on a Qwen3 text LLM, input = question/key/transcript(+answer-match line), trained on GOLD
# transcripts and (when attached) the reader's machine transcripts (noise-matched). One worker per GPU; jobs = 5-fold OOF models and "full".
#   outputs: textclf_oof.npy (1500 x 76, from fold models), textclf_test.npy (3498 x 76, from the full model), adapters.
import os, re, sys, json, math, time, glob, random, subprocess
import numpy as np, pandas as pd

CONFIG = dict(
    jobs=["f0", "f1", "f2", "f3", "f4", "full"],   # distributed round-robin over the GPUs
    epochs=2, lr=1e-4, head_lr=1e-3, r=16, alpha=32, bs=4, ga=2, max_len=640, label_smoothing=0.1,
    use_machine=True,            # add reader_oof_all.csv rows (machine transcripts) as extra training copies when attached
    model_hint="qwen-3",         # substring of the model folder; falls back to model_type qwen3
    seed=42,
)
WORK = "/kaggle/working"


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)


def find_model():
    for cfg in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)):
        try:
            c = json.load(open(cfg))
            if c.get("model_type") in ("qwen3",) and "vl" not in cfg.lower():
                return os.path.dirname(cfg)
        except Exception:
            pass
    return None


def find_data_dir():
    c = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "taxonomy_v1.csv"))]
    return os.path.dirname(c[0])


def build_input(r, work, machine: bool, match_level: int, p_match=None):
    """Compact classification prompt; the model sees the question, key, working and the answer check."""
    mtxt = ["no match", "same value, different form", "match"][match_level]
    conf = f" (reader confidence {p_match:.2f})" if p_match is not None and not math.isnan(p_match) else ""
    note = " (OCR, may contain reading errors)" if machine else ""
    return (f"Grade {r.grade} | Topic: {r.topic_name}\nQuestion: {str(r.question_text)[:500]}\nAnswer key: {r.correct_answer}\n"
            f"Student's working{note}:\n{str(work)[:1300]}\nFinal answer vs key: {mtxt}{conf}\nRoot misconception code:")


def gold_last_line(t):
    lines = [l for l in str(t).splitlines() if l.strip()]
    for l in reversed(lines):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip(); s2 = re.sub(r"\[.*?\]", "", s).strip()
        if s2 and not is_comment_line(s2):
            return s2
    return ""


def make_rows(train, test, reader_oof, reader_test, classes):
    """Returns train_rows (list of dict text,label,fold,trace_id,machine) and test_rows."""
    c2i = {c: i for i, c in enumerate(classes)}
    rows = []
    for r in train.itertuples():
        lvl = answers_match(gold_last_line(r.transcription_steps), r.correct_answer)
        rows.append(dict(trace_id=r.trace_id, fold=r.fold, label=c2i[r.root_code], machine=0, text=build_input(r, r.transcription_steps, False, lvl)))
    if reader_oof is not None:
        tr_idx = {r.trace_id: r for r in train.itertuples()}
        for x in reader_oof.itertuples():
            r = tr_idx.get(x.trace_id)
            if r is None: continue
            lvl = answers_match(str(getattr(x, "final", "")), r.correct_answer); pm = getattr(x, "p_match", float("nan"))
            rows.append(dict(trace_id=r.trace_id, fold=r.fold, label=c2i[r.root_code], machine=1, source=getattr(x, "source", "reader"),
                             text=build_input(r, x.text, True, lvl, float(pm) if pm == pm else None)))
    trows = []
    if reader_test is not None:
        rt = reader_test.set_index("trace_id")
        for r in test.itertuples():
            x = rt.loc[r.trace_id] if r.trace_id in rt.index else None
            work = x["text"] if x is not None else ""; lvl = answers_match(str(x.get("final", "")), r.correct_answer) if x is not None else 0
            trows.append(dict(trace_id=r.trace_id, text=build_input(r, work, True, lvl, float(x.get("p_match", float("nan"))) if x is not None else None)))
    return rows, trows


def worker(job):
    import torch, torch.nn as nn
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    t0 = time.time(); rng = np.random.RandomState(CONFIG["seed"]); torch.manual_seed(CONFIG["seed"])
    MODEL = find_model(); DATA = find_data_dir()
    train = pd.read_csv(f"{DATA}/train.csv"); test = pd.read_csv(f"{DATA}/test.csv"); tax = pd.read_csv(f"{DATA}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); K = len(classes)
    folds = make_folds(train, 5, 42); fold = np.zeros(len(train), int)
    for k, (_, va) in enumerate(folds):
        fold[va] = k
    train["fold"] = fold
    reader_oof = reader_test = None
    if CONFIG["use_machine"]:
        parts = sorted(glob.glob("/kaggle/input/**/reader_oof_rf*.csv", recursive=True)) + glob.glob("/kaggle/input/**/reader_oof_all.csv", recursive=True)
        reader_oof = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("trace_id") if parts else None
        # public zero-shot OCR of ALL train rows (attached public kernel output) as additional noise copies
        pub = glob.glob("/kaggle/input/**/ocr_train_qwen3.5-9b.csv", recursive=True)
        if pub:
            po = pd.read_csv(pub[0]).rename(columns={"ocr": "text"}); po["text"] = po["text"].fillna("")
            po["final"] = po["text"].map(lambda t: next((re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip() for l in reversed(str(t).splitlines()) if l.strip()), ""))
            po["p_match"] = float("nan"); po["source"] = "public"
            reader_oof = pd.concat([reader_oof.assign(source="reader"), po]) if reader_oof is not None else po
        p = glob.glob("/kaggle/input/**/reader_test.csv", recursive=True); reader_test = pd.read_csv(p[0]) if p else None
        print("machine transcripts: oof", 0 if reader_oof is None else len(reader_oof), "| test", 0 if reader_test is None else len(reader_test), flush=True)
    rows, trows = make_rows(train, test, reader_oof, reader_test, classes)
    print(f"[{job}] model {MODEL} | train rows {len(rows)} (machine {sum(r['machine'] for r in rows)}) | test rows {len(trows)}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    cfg = LoraConfig(r=CONFIG["r"], lora_alpha=CONFIG["alpha"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    hidden = model.config.hidden_size
    head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(0.1), nn.Linear(hidden, K)).to(0).float()
    if job == "full":
        tr_rows, va_rows = rows, []
    else:
        k = int(job[-1]); tr_rows = [r for r in rows if r["fold"] != k]; va_rows = [r for r in rows if r["fold"] == k and r["machine"] == 0]
        va_rows_m = [r for r in rows if r["fold"] == k and r["machine"] == 1 and r.get("source") == "reader"]
        va_rows_p = [r for r in rows if r["fold"] == k and r["machine"] == 1 and r.get("source") == "public"]
    counts = np.bincount([r["label"] for r in tr_rows], minlength=K) + 1.0
    with torch.no_grad(): head[2].bias.copy_(torch.log(torch.tensor(counts / counts.sum())).float())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": params, "lr": CONFIG["lr"]}, {"params": head.parameters(), "lr": CONFIG["head_lr"]}], weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr_rows) / (CONFIG["bs"] * CONFIG["ga"])); total = steps_per_epoch * CONFIG["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / total))))
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12); lossf = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])

    def forward_logits(batch_texts):
        enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=CONFIG["max_len"]).to(0)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1][:, -1].float()
        return head(h)

    step = 0; nans = 0
    for ep in range(CONFIG["epochs"]):
        model.train(); head.train(); order = rng.permutation(len(tr_rows)); t1 = time.time(); losses = []
        for i in range(0, len(order), CONFIG["bs"]):
            b = [tr_rows[j] for j in order[i:i + CONFIG["bs"]]]
            logits = forward_logits([r["text"] for r in b])
            loss = lossf(logits, torch.tensor([r["label"] for r in b], device=0)) / CONFIG["ga"]
            if not torch.isfinite(loss):
                nans += 1; opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward(); losses.append(loss.item() * CONFIG["ga"])
            if ((i // CONFIG["bs"]) + 1) % CONFIG["ga"] == 0:
                scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0).item()
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
                if step % 25 == 0:
                    el = time.time() - t1
                    print(f"[{job}] ep {ep} step {step}/{total} loss {np.mean(losses[-50:]):.3f} gnorm {gn:.2f} nans {nans} | {el / (i + CONFIG['bs']):.2f} s/sample | peak {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB", flush=True)
        print(f"[{job}] epoch {ep + 1}: loss {np.mean(losses):.3f} | {(time.time() - t1) / 60:.0f} min", flush=True)
    model.save_pretrained(f"{WORK}/textclf_{job}"); torch.save(head.state_dict(), f"{WORK}/textclf_{job}/head.pt")

    @torch.no_grad()
    def predict(rws, bs=8):
        model.eval(); head.eval(); P = np.zeros((len(rws), K), np.float32)
        for i in range(0, len(rws), bs):
            lg = forward_logits([r["text"] for r in rws[i:i + bs]])
            P[i:i + bs] = torch.softmax(lg, -1).cpu().numpy()
        return P

    if job == "full":
        if trows:
            P = predict(trows); np.save(f"{WORK}/textclf_test.npy", P)
            pd.DataFrame({"trace_id": [r["trace_id"] for r in trows]}).to_csv(f"{WORK}/textclf_test_ids.csv", index=False)
            print(f"[{job}] test predictions saved {P.shape}", flush=True)
        else:
            print(f"[{job}] no reader_test.csv attached: no test predictions (train-only run)", flush=True)
    else:
        for tag, rws in [("gold", va_rows), ("machine", va_rows_m), ("public", va_rows_p)]:
            if not rws: continue
            P = predict(rws); y = np.array([r["label"] for r in rws])
            top = np.argsort(-P, 1)[:, :3]; hit = top == y[:, None]; sc = np.where(hit.any(1), 1 / (hit.argmax(1) + 1), 0).mean()
            print(f"[{job}] OOF ({tag} transcripts) n={len(rws)} MAP@3 {sc:.4f} top1 {(top[:, 0] == y).mean():.3f}", flush=True)
            np.save(f"{WORK}/textclf_oof_{job}_{tag}.npy", P); pd.DataFrame({"trace_id": [r["trace_id"] for r in rws]}).to_csv(f"{WORK}/textclf_oof_{job}_{tag}_ids.csv", index=False)
    print(f"[{job}] done in {(time.time() - t0) / 60:.0f} min", flush=True)


def main():
    if os.environ.get("TC_ROLE") == "worker":
        return worker(os.environ["TC_JOB"])
    pip("peft>=0.14", "accelerate")
    n_gpu = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
    queues = [[j for i, j in enumerate(CONFIG["jobs"]) if i % n_gpu == g] for g in range(n_gpu)]
    procs = []
    for g, q in enumerate(queues):
        cmd = " && ".join(f"TC_ROLE=worker TC_JOB={j} CUDA_VISIBLE_DEVICES={g} {sys.executable} {os.path.abspath(__file__)}" for j in q)
        log = open(f"{WORK}/worker_gpu{g}.log", "w")
        procs.append((g, subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT))); print("GPU", g, "queue", q, flush=True)
        time.sleep(45)
    while any(p.poll() is None for _, p in procs):
        time.sleep(60)
        for g, _ in procs:
            try:
                lines = open(f"{WORK}/worker_gpu{g}.log", encoding="utf-8", errors="replace").read().splitlines()
                if lines: print(f"<gpu{g}> {lines[-1][:220]}", flush=True)
            except Exception:
                pass
    for g, p in procs:
        print("GPU", g, "exit", p.returncode, flush=True)
    # assemble OOF matrices
    DATA = find_data_dir(); train = pd.read_csv(f"{DATA}/train.csv"); tax = pd.read_csv(f"{DATA}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; idx = {t: i for i, t in enumerate(train.trace_id)}
    for tag in ["gold", "machine", "public"]:
        parts = sorted(glob.glob(f"{WORK}/textclf_oof_f*_{tag}.npy"))
        if not parts: continue
        M = np.zeros((len(train), len(classes)), np.float32); seen = np.zeros(len(train), bool)
        for p in parts:
            ids = pd.read_csv(p.replace(".npy", "_ids.csv")).trace_id; P = np.load(p)
            for t, row in zip(ids, P): M[idx[t]] = row; seen[idx[t]] = True
        y = train.root_code.map(c2i).values; top = np.argsort(-M, 1)[:, :3]; hit = top == y[:, None]
        sc = np.where(hit.any(1), 1 / (hit.argmax(1) + 1), 0)[seen].mean()
        print(f"[ALL] OOF ({tag}) rows {seen.sum()} MAP@3 {sc:.4f} top1 {(top[:, 0] == y)[seen].mean():.3f}", flush=True)
        np.save(f"{WORK}/textclf_oof_{tag}.npy", M)
        json.dump(dict(tag=tag, map3=float(sc), rows=int(seen.sum())), open(f"{WORK}/textclf_oof_{tag}_report.json", "w"))


if __name__ == "__main__":
    main()
