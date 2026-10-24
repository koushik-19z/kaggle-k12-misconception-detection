# BUNDLE: common, answers
# Reader production kernel (GPU T4 x2): QLoRA Qwen3-VL-8B-Instruct reader (gold "L# | ..." lines + FINAL + MATCH), plain HF + PEFT + bnb fp16.
#   task "train":  spawns one worker per GPU; each worker trains on rows with rfold != k (or ALL rows for "star"), saves the adapter per epoch,
#                  then transcribes its held-out third -> reader_oof_rf{k}.csv (text, final, match_flag, p_match). Resumable per epoch.
#   task "infer":  loads an attached adapter (R*) and transcribes test (or train) rows in two GPU shards -> reader_<split>.csv.
# Edit CONFIG, build with tools/build_kernel.py, push. Outputs stay private (transcripts of competition images).
import os, re, sys, json, math, time, glob, random, subprocess
import numpy as np, pandas as pd

CONFIG = dict(
    task="train",                 # "train" | "infer"
    jobs=["rf0", "rf1"],          # train: up to 2 jobs run concurrently (one per GPU): rf0/rf1/rf2/star
    epochs=2, lr=1e-4, r=16, alpha=32, ga=8, max_pixels=768 * 768, max_new=400, batch_infer=4,
    infer_split="test",           # infer: "test" | "train"
    adapter_hint="adapter_star",  # infer: folder name of the adapter under /kaggle/input/**
    seed=42,
)
WORK = "/kaggle/working"
MIN_PIXELS = 256 * 32 * 32
PROMPT = ("Transcribe this Indonesian student's handwritten maths working EXACTLY as written, line by line, in the format \"L1 | ...\". "
          "Keep every mistake; never solve or correct anything; use simple LaTeX for fractions, powers and roots; write crossed-out text as "
          "[crossed out: ...] and describe drawings or tables in [brackets]. After the lines write \"FINAL | <the student's final answer exactly as "
          "written, or ?>\" and then \"MATCH | YES\" if that final answer equals the answer key, else \"MATCH | NO\".\n"
          "Grade {g} | Topic: {topic}\nQuestion: {q}\nAnswer key: {key}")


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)


def find_local_model(model_type, root="/kaggle/input", max_depth=7):
    for depth in range(1, max_depth + 1):
        for cfg in sorted(glob.glob(os.path.join(root, *["*"] * depth, "config.json"))):
            try:
                if json.load(open(cfg)).get("model_type") == model_type:
                    return os.path.dirname(cfg)
            except Exception:
                pass
    return None


def find_data_dir():
    c = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "taxonomy_v1.csv"))]
    return os.path.dirname(c[0])


def gold_final(t):
    lines = [l for l in str(t).splitlines() if l.strip()]
    for l in reversed(lines):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip(); s2 = re.sub(r"\[.*?\]", "", s).strip()
        if s2 and not is_comment_line(s2):
            return s2[:80]
    return "?"


def target_text(r):
    match = "YES" if str(r.final_answer_correct).lower() in ("true", "1") else "NO"
    return f"{str(r.transcription_steps).strip()[:1400]}\nFINAL | {gold_final(r.transcription_steps)}\nMATCH | {match}"


def strip_notes(t):
    t = re.sub(r"\[[^\]]*\]", " ", str(t)); t = re.sub(r"^\s*L\d+\s*\|\s*", "", t, flags=re.M)
    t = re.sub(r"^(FINAL|MATCH)\s*\|.*$", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip().lower()


def cer(pred, gold):
    import difflib
    a, b = strip_notes(pred), strip_notes(gold)
    return 1.0 if not b else 1 - difflib.SequenceMatcher(None, a, b).ratio()


def load_image(path, max_pixels):
    from PIL import Image, ImageOps
    im = Image.open(path)
    s = math.sqrt(max_pixels / (im.width * im.height))
    if s < 1:
        im.draft("RGB", (int(im.width * s), int(im.height * s)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    s = math.sqrt(max_pixels / (im.width * im.height))
    if s < 1:
        im = im.resize((max(32, int(im.width * s)), max(32, int(im.height * s))), Image.BICUBIC)
    return im


def rfold_split(train):
    from sklearn.model_selection import StratifiedKFold
    vc = train.root_code.value_counts(); strat = train.root_code.where(train.root_code.map(vc) >= 3, "RARE")
    rf = np.zeros(len(train), int)
    for k, (_, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=7).split(train, strat)):
        rf[va] = k
    return rf


# ----------------------------------------------------------------------------- model
def load_base(model_dir, device=0):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
    proc = AutoProcessor.from_pretrained(model_dir)
    ip = proc.image_processor; ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": CONFIG["max_pixels"]}
    if hasattr(ip, "min_pixels"): ip.min_pixels, ip.max_pixels = MIN_PIXELS, CONFIG["max_pixels"]
    proc.tokenizer.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
                             llm_int8_skip_modules=["visual", "lm_head", "merger"])
    model = AutoModelForImageTextToText.from_pretrained(model_dir, quantization_config=bnb, dtype=torch.float16, device_map={"": device}, attn_implementation="sdpa")
    return model, proc


def user_msg(r):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(g=r.grade, topic=r.topic_name, q=str(r.question_text)[:600], key=r.correct_answer)}]}]


def transcribe(model, proc, rows, img_dir, out_csv, bs=4, resume=True):
    """Greedy generation + a second forward pass to read P(YES) at the MATCH token. Flushes every batch; resumable."""
    import torch
    done = {}
    if resume and os.path.exists(out_csv):
        d = pd.read_csv(out_csv); done = {r["trace_id"]: r for r in d.to_dict("records")}; print("resuming", len(done), "rows", flush=True)
    yes_ids = [t for t in (proc.tokenizer.convert_tokens_to_ids("YES"), proc.tokenizer.convert_tokens_to_ids("ĠYES")) if isinstance(t, int)]
    no_ids = [t for t in (proc.tokenizer.convert_tokens_to_ids("NO"), proc.tokenizer.convert_tokens_to_ids("ĠNO")) if isinstance(t, int)]
    model.eval(); todo = [r for r in rows.itertuples() if r.trace_id not in done]; t0 = time.time()
    for i in range(0, len(todo), bs):
        b = todo[i:i + bs]
        texts = [proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True) for r in b]
        imgs = [load_image(f"{img_dir}/{r.image_file}", CONFIG["max_pixels"]) for r in b]
        with torch.no_grad():
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(model.device)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model.generate(**inp, max_new_tokens=CONFIG["max_new"], do_sample=False, repetition_penalty=1.05)
            gen = out[:, inp["input_ids"].shape[1]:]
            dec = proc.batch_decode(gen, skip_special_tokens=True)
            # p_match: forward on prompt + generated text truncated right after "MATCH |"
            pm = []
            for j, (r, d) in enumerate(zip(b, dec)):
                k = d.find("MATCH |")
                if k < 0:
                    pm.append(float("nan")); continue
                prefix = texts[j] + d[:k + len("MATCH |")]
                e = proc(text=[prefix], images=[imgs[j]], return_tensors="pt").to(model.device)
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(**e).logits[0, -1].float()
                ly = torch.logsumexp(lg[yes_ids], 0) if yes_ids else torch.tensor(-1e9); ln = torch.logsumexp(lg[no_ids], 0) if no_ids else torch.tensor(-1e9)
                pm.append(float(torch.sigmoid(ly - ln)))
        for r, d, p in zip(b, dec, pm):
            m = re.search(r"FINAL\s*\|\s*(.+)", d); fin = m.group(1).strip() if m else ""
            mm = re.search(r"MATCH\s*\|\s*(YES|NO)", d)
            done[r.trace_id] = dict(trace_id=r.trace_id, text=d, final=fin, match_flag=mm.group(1) if mm else "", p_match=p,
                                    n_lines=len(re.findall(r"L\d+\s*\|", d)), cut=int(gen.shape[1] >= CONFIG["max_new"]))
        pd.DataFrame(list(done.values())).to_csv(out_csv, index=False)
        if (i // bs) % 10 == 0:
            el = time.time() - t0; n = i + len(b)
            print(f"  {n}/{len(todo)} {el / n:.2f} s/img ETA {el / n * (len(todo) - n) / 60:.1f} min", flush=True)
    return pd.DataFrame(list(done.values()))


def train_worker(job):
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    t0 = time.time(); rng = np.random.RandomState(CONFIG["seed"])
    MODEL = find_local_model("qwen3_vl"); DATA = find_data_dir()
    train = pd.read_csv(f"{DATA}/train.csv"); train["rfold"] = rfold_split(train)
    if job == "star":
        tr, ho = train, train.iloc[:0]
    else:
        k = int(job[-1]); tr, ho = train[train.rfold != k], train[train.rfold == k]
    outdir = f"{WORK}/adapter_{job}"; os.makedirs(outdir, exist_ok=True)
    model, proc = load_base(MODEL, 0)
    print(f"[{job}] train {len(tr)} held-out {len(ho)} | loaded in {time.time() - t0:.0f}s", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    start_epoch = 0
    if os.path.exists(f"{outdir}/epoch.json"):
        start_epoch = json.load(open(f"{outdir}/epoch.json"))["epoch"]
        model = PeftModel.from_pretrained(model, outdir, is_trainable=True); print(f"[{job}] resumed after epoch {start_epoch}", flush=True)
    else:
        cfg = LoraConfig(r=CONFIG["r"], lora_alpha=CONFIG["alpha"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], exclude_modules=r".*(visual|vision|merger).*")
        model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=0.01); scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12)
    steps_per_epoch = math.ceil(len(tr) / CONFIG["ga"]); total = steps_per_epoch * CONFIG["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / total))))
    for _ in range(start_epoch * steps_per_epoch):
        sched.step()
    GA = CONFIG["ga"]; nans = 0; log = []
    for ep in range(start_epoch, CONFIG["epochs"]):
        model.train(); order = rng.permutation(len(tr)); t1 = time.time(); losses = []
        for i, idx in enumerate(order):
            r = tr.iloc[idx]
            msgs = user_msg(r) + [{"role": "assistant", "content": [{"type": "text", "text": target_text(r)}]}]
            full = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt = proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True)
            img = load_image(f"{DATA}/images/train/{r.image_file}", CONFIG["max_pixels"])
            enc = proc(text=[full], images=[img], return_tensors="pt")
            p_len = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
            labels = enc["input_ids"].clone(); labels[:, :p_len] = -100
            enc = {kk: v.to(model.device) for kk, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**enc, labels=labels.to(model.device)).loss / GA
            if not torch.isfinite(loss):
                nans += 1; opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward(); losses.append(loss.item() * GA)
            if (i + 1) % GA == 0 or i == len(order) - 1:
                scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                if not math.isfinite(gn): nans += 1
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step = (i + 1) // GA
                if step % 10 == 0:
                    el = time.time() - t1
                    print(f"[{job}] ep {ep} step {step}/{steps_per_epoch} loss {np.mean(losses[-GA * 10:]):.3f} gnorm {gn:.2f} nans {nans} | {el / (i + 1):.2f} s/sample | "
                          f"ETA epoch {el / (i + 1) * (len(order) - i - 1) / 60:.0f} min | peak {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB", flush=True)
        model.save_pretrained(outdir); json.dump({"epoch": ep + 1, "loss": float(np.mean(losses[-50:])), "nans": nans}, open(f"{outdir}/epoch.json", "w"))
        log.append(dict(epoch=ep + 1, loss=float(np.mean(losses)), s_per_sample=(time.time() - t1) / len(order)))
        print(f"[{job}] epoch {ep + 1} done: loss {np.mean(losses):.3f} | {(time.time() - t1) / 60:.0f} min", flush=True)
    json.dump(dict(job=job, log=log, nans=nans, config=CONFIG), open(f"{outdir}/train_log.json", "w"), indent=1)
    model.gradient_checkpointing_disable()
    if len(ho):
        d = transcribe(model, proc, ho, f"{DATA}/images/train", f"{WORK}/reader_oof_{job}.csv", bs=CONFIG["batch_infer"])
        d = d.merge(ho[["trace_id", "transcription_steps", "final_answer_correct", "correct_answer"]], on="trace_id")
        d["cer"] = [cer(t, g) for t, g in zip(d.text, d.transcription_steps)]
        fac = d.final_answer_correct.astype(str).str.lower().isin(["true", "1"])
        sym = np.array([answers_match(f, k) for f, k in zip(d.final.fillna(""), d.correct_answer)])
        rep = dict(job=job, n=len(d), cer_mean=float(d.cer.mean()), cer_median=float(d.cer.median()), flag_acc=float(((d.match_flag == "YES") == fac).mean()),
                   pmatch_acc=float(((d.p_match > 0.5) == fac).mean()), sym_exact_acc=float(((sym == 2) == fac).mean()), cut=float(d.cut.mean()), minutes=(time.time() - t0) / 60)
        json.dump(rep, open(f"{WORK}/reader_oof_{job}_report.json", "w"), indent=1); print(f"[{job}] OOF report", json.dumps(rep), flush=True)
    print(f"[{job}] finished in {(time.time() - t0) / 60:.0f} min", flush=True)


def infer_worker(shard, n_shards):
    import torch
    from peft import PeftModel
    t0 = time.time(); MODEL = find_local_model("qwen3_vl"); DATA = find_data_dir()
    split = CONFIG["infer_split"]; df = pd.read_csv(f"{DATA}/{split}.csv")
    # shard by question so a shard's batches share lengths; stable across runs
    q_order = {q: i for i, q in enumerate(sorted(df.question_id.unique()))}
    df = df[df.question_id.map(q_order) % n_shards == shard].sort_values("question_id").reset_index(drop=True)
    model, proc = load_base(MODEL, 0)
    adapters = [p for p in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True) if CONFIG["adapter_hint"] in p]
    assert adapters, "adapter not found"
    model = PeftModel.from_pretrained(model, os.path.dirname(adapters[0])); model.eval()
    print(f"[infer shard {shard}] {len(df)} rows | adapter {adapters[0]} | loaded in {time.time() - t0:.0f}s", flush=True)
    transcribe(model, proc, df, f"{DATA}/images/{split}", f"{WORK}/reader_{split}_shard{shard}.csv", bs=CONFIG["batch_infer"])
    print(f"[infer shard {shard}] done in {(time.time() - t0) / 60:.0f} min", flush=True)


def main():
    role = os.environ.get("READER_ROLE")
    if role == "train":
        return train_worker(os.environ["READER_JOB"])
    if role == "infer":
        return infer_worker(int(os.environ["READER_SHARD"]), int(os.environ["READER_NSHARDS"]))
    # orchestrator: install deps once, spawn one worker per GPU, stream their logs
    pip("bitsandbytes>=0.45", "peft>=0.14", "accelerate")
    n_gpu = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
    jobs = CONFIG["jobs"] if CONFIG["task"] == "train" else [str(i) for i in range(n_gpu)]
    procs = []
    for gi, job in enumerate(jobs[:n_gpu]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gi), READER_ROLE=CONFIG["task"], READER_JOB=job, READER_SHARD=job, READER_NSHARDS=str(min(len(jobs), n_gpu)))
        log = open(f"{WORK}/worker_{job}.log", "w")
        procs.append((job, subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env, stdout=log, stderr=subprocess.STDOUT)))
        print("spawned", job, "on GPU", gi, flush=True); time.sleep(90 if gi == 0 else 0)  # stagger: let the first finish loading (RAM)
    while any(p.poll() is None for _, p in procs):
        time.sleep(60)
        for job, _ in procs:
            try:
                lines = open(f"{WORK}/worker_{job}.log", encoding="utf-8", errors="replace").read().splitlines()
                if lines: print(f"<{job}> {lines[-1][:220]}", flush=True)
            except Exception:
                pass
    for job, p in procs:
        print(job, "exit code", p.returncode, flush=True)
    if CONFIG["task"] == "infer":
        parts = [pd.read_csv(p) for p in sorted(glob.glob(f"{WORK}/reader_{CONFIG['infer_split']}_shard*.csv"))]
        pd.concat(parts).drop_duplicates("trace_id").to_csv(f"{WORK}/reader_{CONFIG['infer_split']}.csv", index=False)
        print("merged", sum(len(p) for p in parts), "rows", flush=True)


if __name__ == "__main__":
    main()
