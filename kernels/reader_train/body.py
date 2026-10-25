# BUNDLE: common, answers, vllm_utils
# Reader production kernel (GPU T4 x2): QLoRA Qwen3-VL-8B-Instruct reader (gold "L# | ..." lines + FINAL + MATCH), plain HF + PEFT + bnb fp16.
#   task "train": one training worker per GPU (jobs rf0/rf1/rf2/star), checkpoints every 100 samples, watchdog restarts a stalled worker from
#                 its checkpoint; afterwards the held-out thirds are transcribed with vLLM (TP=2) + the fold adapters -> reader_oof_rf{k}.csv
#                 (text, final, match_flag, p_match). HF generation is the fallback if vLLM+LoRA fails.
#   task "infer": vLLM (TP=2) + an attached adapter (R*) transcribes test (or train) -> reader_<split>.csv.
import os, re, sys, json, math, time, glob, random, subprocess, signal
import numpy as np, pandas as pd

CONFIG = dict(
    task="train",                 # "train" | "infer"
    jobs=["star", "rf0"],         # train: up to 2 jobs concurrently (one per GPU): rf0/rf1/rf2/star
    epochs=2, lr=1e-4, r=16, alpha=32, ga=8, max_pixels=768 * 768, max_new=400,
    infer_split="test",           # infer: "test" | "train"
    adapter_hint="adapter_star",  # infer: folder name of the adapter under /kaggle/input/**
    stall_minutes=25, seed=42,
    time_budget_min=85.0, infer_chunk=64, infer_seqs=32, infer_eager=False,   # infer: stop starting chunks past this elapsed time (one ~90 min run)
)
WORK = "/kaggle/working"
MIN_PIXELS = 256 * 32 * 32
PROMPT = ("Transcribe this Indonesian student's handwritten maths working EXACTLY as written, line by line, in the format \"L1 | ...\". "
          "Keep every mistake; never solve or correct anything; use simple LaTeX for fractions, powers and roots; write crossed-out text as "
          "[crossed out: ...] and describe drawings or tables in [brackets]. After the lines write \"FINAL | <the student's final answer exactly as "
          "written, or ?>\" and then \"MATCH | YES\" if that final answer equals the answer key, else \"MATCH | NO\".\n"
          "Grade {g} | Topic: {topic}\nQuestion: {q}\nAnswer key: {key}")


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


def rfold_split(train):
    from sklearn.model_selection import StratifiedKFold
    vc = train.root_code.value_counts(); strat = train.root_code.where(train.root_code.map(vc) >= 3, "RARE")
    rf = np.zeros(len(train), int)
    for k, (_, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=7).split(train, strat)):
        rf[va] = k
    return rf


def user_msg(r):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(g=r.grade, topic=r.topic_name, q=str(r.question_text)[:600], key=r.correct_answer)}]}]


def parse_reader(d):
    m = re.search(r"FINAL\s*\|\s*(.+)", d); fin = m.group(1).strip() if m else ""
    mm = re.search(r"MATCH\s*\|\s*(YES|NO)", d)
    return fin, (mm.group(1) if mm else "")


# ----------------------------------------------------------------------------- training worker (HF + PEFT + bnb)
def load_base_4bit(model_dir, device=0):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
    proc = AutoProcessor.from_pretrained(model_dir)
    ip = proc.image_processor; ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": CONFIG["max_pixels"]}
    if hasattr(ip, "min_pixels"): ip.min_pixels, ip.max_pixels = MIN_PIXELS, CONFIG["max_pixels"]
    proc.tokenizer.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
                             llm_int8_skip_modules=["visual", "model.visual", "lm_head", "merger", "deepstack_merger_list"])
    model = AutoModelForImageTextToText.from_pretrained(model_dir, quantization_config=bnb, dtype=torch.float16, device_map={"": device}, attn_implementation="sdpa")
    n_vis_q = sum(1 for n, m in model.named_modules() if "visual" in n and type(m).__name__ == "Linear4bit")
    n_q = sum(1 for n, m in model.named_modules() if type(m).__name__ == "Linear4bit")
    print(f"quantized Linear4bit modules: {n_q} total, {n_vis_q} inside the vision tower", flush=True)
    if n_vis_q:
        # keep the vision tower in fp16: reload those weights unquantized
        print("WARNING: vision tower got quantized; de-quantizing by reloading it in fp16", flush=True)
        from transformers import AutoModelForImageTextToText as _M
        ref = _M.from_pretrained(model_dir, dtype=torch.float16, device_map="cpu", attn_implementation="sdpa")
        import torch.nn as nn
        for name, mod in list(model.named_modules()):
            if "visual" in name and type(mod).__name__ == "Linear4bit":
                src = dict(ref.named_modules())[name]
                new = nn.Linear(src.in_features, src.out_features, bias=src.bias is not None).to(torch.float16)
                new.weight.data = src.weight.data.clone().to(torch.float16);
                if src.bias is not None: new.bias.data = src.bias.data.clone().to(torch.float16)
                parent = model.get_submodule(name.rsplit(".", 1)[0]); setattr(parent, name.rsplit(".", 1)[1], new.to(device))
        del ref; import gc; gc.collect()
        print("vision tower restored to fp16", flush=True)
    return model, proc


def train_worker(job):
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.time(); rng = np.random.RandomState(CONFIG["seed"])
    MODEL = find_model_dir(model_type="qwen3_vl"); DATA = find_data_dir()
    train = pd.read_csv(f"{DATA}/train.csv"); train["rfold"] = rfold_split(train)
    tr = train if job == "star" else train[train.rfold != int(job[-1])]
    outdir = f"{WORK}/adapter_{job}"; os.makedirs(outdir, exist_ok=True)
    state_path = f"{outdir}/state.json"
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"epoch": 0, "sample": 0, "nans": 0}
    if state.get("done"):
        print(f"[{job}] already finished", flush=True); return
    model, proc = load_base_4bit(MODEL, 0)
    print(f"[{job}] train rows {len(tr)} | loaded in {time.time() - t0:.0f}s | resume state {state}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    if os.path.exists(f"{outdir}/adapter_config.json"):
        model = PeftModel.from_pretrained(model, outdir, is_trainable=True); print(f"[{job}] adapter restored", flush=True)
    else:
        cfg = LoraConfig(r=CONFIG["r"], lora_alpha=CONFIG["alpha"], lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], exclude_modules=r".*(visual|vision|merger).*")
        model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=0.01); scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12)
    GA = CONFIG["ga"]; steps_per_epoch = math.ceil(len(tr) / GA); total = steps_per_epoch * CONFIG["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / total))))
    done_steps = state["epoch"] * steps_per_epoch + state["sample"] // GA
    for _ in range(done_steps):
        sched.step()
    if os.path.exists(f"{outdir}/opt.pt"):
        try:
            opt.load_state_dict(torch.load(f"{outdir}/opt.pt", map_location="cuda:0")); print(f"[{job}] optimizer restored", flush=True)
        except Exception as e:
            print(f"[{job}] optimizer not restored: {e!r}", flush=True)

    def save(ep, sample, nans):
        model.save_pretrained(outdir); torch.save(opt.state_dict(), f"{outdir}/opt.pt")
        json.dump({"epoch": ep, "sample": sample, "nans": nans}, open(state_path, "w"))

    nans = state["nans"]
    for ep in range(state["epoch"], CONFIG["epochs"]):
        model.train(); order = np.random.RandomState(CONFIG["seed"] + ep).permutation(len(tr)); t1 = time.time(); losses = []
        start = state["sample"] if ep == state["epoch"] else 0
        for i in range(start, len(order)):
            r = tr.iloc[order[i]]
            try:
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
            except torch.cuda.OutOfMemoryError:
                print(f"[{job}] OOM on sample {i} ({r.trace_id}), skipped", flush=True); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); continue
            if (i + 1) % GA == 0 or i == len(order) - 1:
                scaler.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                if not math.isfinite(gn): nans += 1
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step = (i + 1) // GA
                if step % 10 == 0:
                    el = time.time() - t1; n_done = i + 1 - start
                    print(f"[{job}] ep {ep} step {step}/{steps_per_epoch} loss {np.mean(losses[-GA * 10:]):.3f} gnorm {gn:.2f} nans {nans} | {el / max(n_done, 1):.2f} s/sample | "
                          f"ETA epoch {el / max(n_done, 1) * (len(order) - i - 1) / 60:.0f} min | peak {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB | {time.strftime('%H:%M:%S')}", flush=True)
            if (i + 1) % 100 == 0:
                save(ep, i + 1, nans)
        save(ep + 1, 0, nans)
        print(f"[{job}] epoch {ep + 1} done: loss {np.mean(losses) if losses else float('nan'):.3f} | {(time.time() - t1) / 60:.0f} min", flush=True)
    json.dump({"epoch": CONFIG["epochs"], "sample": 0, "nans": nans, "done": True}, open(state_path, "w"))
    if os.path.exists(f"{outdir}/opt.pt"):
        os.remove(f"{outdir}/opt.pt")
    print(f"[{job}] finished in {(time.time() - t0) / 60:.0f} min", flush=True)


# ----------------------------------------------------------------------------- transcription with vLLM (+ LoRA)
def vllm_transcribe(model_dir, jobs_rows, adapters, split, img_dir, out_prefix):
    """jobs_rows: {job: DataFrame}; adapters: {job: adapter_dir or None}. Writes {out_prefix}_{job}.csv. Returns True on success."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoProcessor
    use_lora = any(v for v in adapters.values())
    kw = dict(model=model_dir, dtype="half", tensor_parallel_size=2, seed=CONFIG["seed"], max_model_len=3072, max_num_seqs=24, gpu_memory_utilization=0.90,
              enforce_eager=False, limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": CONFIG["max_pixels"]},
              disable_custom_all_reduce=True, max_logprobs=8)
    if use_lora:
        kw.update(enable_lora=True, max_lora_rank=CONFIG["r"], max_loras=max(1, len([a for a in adapters.values() if a])))
    t = time.time(); llm = LLM(**kw); print(f"vLLM reader engine up in {time.time() - t:.0f}s (lora={use_lora})", flush=True)
    proc = AutoProcessor.from_pretrained(model_dir)
    tok = proc.tokenizer
    yes_ids = {t for t in (tok.convert_tokens_to_ids("YES"), tok.convert_tokens_to_ids("ĠYES")) if isinstance(t, int)}
    no_ids = {t for t in (tok.convert_tokens_to_ids("NO"), tok.convert_tokens_to_ids("ĠNO")) if isinstance(t, int)}
    sp = SamplingParams(temperature=0.0, max_tokens=CONFIG["max_new"], repetition_penalty=1.05, logprobs=8, seed=CONFIG["seed"])
    for li, (job, rows) in enumerate(jobs_rows.items(), start=1):
        reqs = [{"prompt": proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True),
                 "multi_modal_data": {"image": load_image(f"{img_dir}/{r.image_file}", CONFIG["max_pixels"])}} for r in rows.itertuples()]
        lr = LoRARequest(job, li, adapters[job]) if adapters.get(job) else None
        t1 = time.time(); outs = []
        for c in range(0, len(reqs), 96):
            outs += llm.generate(reqs[c:c + 96], sp, lora_request=lr, use_tqdm=False)
            print(f"  [{job}] {min(c + 96, len(reqs))}/{len(reqs)} {(time.time() - t1) / max(min(c + 96, len(reqs)), 1):.2f} s/img", flush=True)
        recs = []
        for r, o in zip(rows.itertuples(), outs):
            d = o.outputs[0].text; fin, flag = parse_reader(d); p = float("nan")
            # P(YES) at the token right after "MATCH |"
            ids = list(o.outputs[0].token_ids); lps = o.outputs[0].logprobs or []
            for ti in range(len(ids)):
                if ids[ti] in yes_ids or ids[ti] in no_ids:
                    prev = tok.decode(ids[max(0, ti - 4):ti])
                    if "MATCH" in prev and lps and ti < len(lps) and lps[ti]:
                        lp = lps[ti]; ly = [lp[t].logprob for t in yes_ids if t in lp]; ln = [lp[t].logprob for t in no_ids if t in lp]
                        y_ = np.logaddexp.reduce(ly) if ly else -30.0; n_ = np.logaddexp.reduce(ln) if ln else -30.0
                        p = float(1 / (1 + np.exp(n_ - y_))); break
            recs.append(dict(trace_id=r.trace_id, text=d, final=fin, match_flag=flag, p_match=p, n_lines=len(re.findall(r"L\d+\s*\|", d)),
                             cut=int(o.outputs[0].finish_reason == "length")))
        pd.DataFrame(recs).to_csv(f"{out_prefix}_{job}.csv", index=False)
        print(f"[{job}] transcribed {len(recs)} rows in {(time.time() - t1) / 60:.1f} min", flush=True)
    return True


def oof_report(job, df, train):
    d = df.merge(train[["trace_id", "transcription_steps", "final_answer_correct", "correct_answer"]], on="trace_id")
    d["cer"] = [cer(t, g) for t, g in zip(d.text, d.transcription_steps)]
    fac = d.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
    sym = np.array([answers_match(f, k) for f, k in zip(d.final.fillna(""), d.correct_answer)])
    pm = d.p_match.fillna(0.5).values
    rep = dict(job=job, n=len(d), cer_mean=float(d.cer.mean()), cer_median=float(d.cer.median()), flag_acc=float(((d.match_flag == "YES") == fac).mean()),
               pmatch_acc=float(((pm > 0.5) == fac).mean()), sym_exact_acc=float(((sym == 2) == fac).mean()), sym_any_acc=float(((sym >= 1) == fac).mean()),
               cut=float(d.cut.mean()), p_match_nan=float(d.p_match.isna().mean()))
    json.dump(rep, open(f"{WORK}/reader_oof_{job}_report.json", "w"), indent=1); print(f"[{job}] OOF report", json.dumps(rep), flush=True)


def main():
    role = os.environ.get("READER_ROLE")
    if role == "train":
        return train_worker(os.environ["READER_JOB"])
    if CONFIG["task"] == "train":
        pip("bitsandbytes>=0.45", "peft>=0.14", "accelerate")
    DATA = find_data_dir(); train = pd.read_csv(f"{DATA}/train.csv"); train["rfold"] = rfold_split(train)
    MODEL = find_model_dir(model_type="qwen3_vl")
    if CONFIG["task"] == "train":
        n_gpu = len(gpu_info()); jobs = CONFIG["jobs"][:n_gpu]
        procs = {}
        def spawn(job, gi):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gi), READER_ROLE="train", READER_JOB=job)
            log = open(f"{WORK}/worker_{job}.log", "a")
            return subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env, stdout=log, stderr=subprocess.STDOUT)
        for gi, job in enumerate(jobs):
            procs[job] = (gi, spawn(job, gi), 0); print("spawned", job, "on GPU", gi, flush=True); time.sleep(120 if gi == 0 else 0)
        last_size = {j: (0, time.time()) for j in jobs}
        while any(p.poll() is None for _, p, _ in procs.values()):
            time.sleep(60)
            for job, (gi, p, restarts) in list(procs.items()):
                try:
                    size = os.path.getsize(f"{WORK}/worker_{job}.log")
                    lines = open(f"{WORK}/worker_{job}.log", encoding="utf-8", errors="replace").read().splitlines()
                    if lines: print(f"<{job}> {lines[-1][:200]}", flush=True)
                except Exception:
                    size = 0
                if size != last_size[job][0]:
                    last_size[job] = (size, time.time())
                elif p.poll() is None and time.time() - last_size[job][1] > CONFIG["stall_minutes"] * 60 and restarts < 3:
                    print(f"!! {job} stalled for {CONFIG['stall_minutes']} min: killing pid {p.pid} and resuming from its checkpoint", flush=True)
                    p.kill(); time.sleep(20); procs[job] = (gi, spawn(job, gi), restarts + 1); last_size[job] = (0, time.time())
        for job, (gi, p, restarts) in procs.items():
            print(job, "exit code", p.returncode, "restarts", restarts, flush=True)
        # held-out transcription with vLLM + LoRA
        jobs_rows = {j: train[train.rfold == int(j[-1])] for j in jobs if j != "star"}
        adapters = {j: f"{WORK}/adapter_{j}" for j in jobs_rows}
        if jobs_rows:
            ok = False
            try:
                ensure_vllm(); ok = vllm_transcribe(MODEL, jobs_rows, adapters, "train", f"{DATA}/images/train", f"{WORK}/reader_oof")
            except Exception as e:
                print("vLLM+LoRA transcription failed:", repr(e)[:1200], flush=True)
            if ok:
                for j, rows in jobs_rows.items():
                    oof_report(j, pd.read_csv(f"{WORK}/reader_oof_{j}.csv"), train)
        # sanity for star: nothing to transcribe here (test inference runs in the "infer" task)
    else:
        infer_timeboxed(MODEL, DATA, train)


def infer_timeboxed(MODEL, DATA, train):
    """Time-boxed, resumable test transcription: restores reader_<split>.csv from any attached input (the private cache dataset),
    transcribes as many remaining rows as fit in CONFIG['time_budget_min'] from script start, flushes after every chunk."""
    T0 = globals().get("SCRIPT_T0", time.time())
    ensure_vllm()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoProcessor
    split = CONFIG["infer_split"]; df = pd.read_csv(f"{DATA}/{split}.csv")
    cache = ChunkCache(f"{WORK}/reader_{split}.csv")
    todo = df[~df.trace_id.isin(set(cache.rows))].sort_values("question_id").reset_index(drop=True)
    print(f"[infer] cached {len(cache.rows)} | todo {len(todo)} | elapsed {(time.time() - T0) / 60:.1f} min", flush=True)
    if not len(todo):
        cache.flush(); print("nothing to do"); return
    adapters = [p for p in glob.glob("/kaggle/input/**/adapter_config.json", recursive=True) if CONFIG["adapter_hint"] in p]
    assert adapters, "adapter not found"
    adapter = os.path.dirname(adapters[0])
    kw = dict(model=MODEL, dtype="half", tensor_parallel_size=2, seed=CONFIG["seed"], max_model_len=2560, max_num_seqs=CONFIG.get("infer_seqs", 32),
              gpu_memory_utilization=0.90, enforce_eager=CONFIG.get("infer_eager", False), limit_mm_per_prompt={"image": 1, "video": 0},
              mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": CONFIG["max_pixels"]}, disable_custom_all_reduce=True, max_logprobs=8,
              enable_lora=True, max_lora_rank=CONFIG["r"], max_loras=1)
    if not kw["enforce_eager"]:
        kw["max_cudagraph_capture_size"] = kw["max_num_seqs"]
    t = time.time(); llm = LLM(**kw); print(f"[infer] engine up in {time.time() - t:.0f}s | elapsed {(time.time() - T0) / 60:.1f} min", flush=True)
    proc = AutoProcessor.from_pretrained(MODEL); tok = proc.tokenizer
    yes_ids = {t for t in (tok.convert_tokens_to_ids("YES"), tok.convert_tokens_to_ids("ĠYES")) if isinstance(t, int)}
    no_ids = {t for t in (tok.convert_tokens_to_ids("NO"), tok.convert_tokens_to_ids("ĠNO")) if isinstance(t, int)}
    sp = SamplingParams(temperature=0.0, max_tokens=CONFIG["max_new"], repetition_penalty=1.05, logprobs=8, seed=CONFIG["seed"])
    lr = LoRARequest("star", 1, adapter); chunk = CONFIG.get("infer_chunk", 48); budget = CONFIG.get("time_budget_min", 10.0) * 60
    done_now, t_chunks = 0, []
    for c in range(0, len(todo), chunk):
        el = time.time() - T0; est = (np.mean(t_chunks) if t_chunks else 60.0)
        if el + est > budget:
            print(f"[infer] stopping: elapsed {el / 60:.1f} min + est chunk {est / 60:.1f} min > budget {budget / 60:.1f} min", flush=True); break
        rows = todo.iloc[c:c + chunk]; t1 = time.time()
        reqs = [{"prompt": proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True),
                 "multi_modal_data": {"image": load_image(f"{DATA}/images/{split}/{r.image_file}", CONFIG["max_pixels"])}} for r in rows.itertuples()]
        outs = llm.generate(reqs, sp, lora_request=lr, use_tqdm=False)
        for r, o in zip(rows.itertuples(), outs):
            d = o.outputs[0].text; fin, flag = parse_reader(d); p = float("nan")
            ids = list(o.outputs[0].token_ids); lps = o.outputs[0].logprobs or []
            for ti in range(len(ids)):
                if ids[ti] in yes_ids or ids[ti] in no_ids:
                    if "MATCH" in tok.decode(ids[max(0, ti - 4):ti]) and lps and ti < len(lps) and lps[ti]:
                        lp = lps[ti]; ly = [lp[t].logprob for t in yes_ids if t in lp]; ln = [lp[t].logprob for t in no_ids if t in lp]
                        y_ = np.logaddexp.reduce(ly) if ly else -30.0; n_ = np.logaddexp.reduce(ln) if ln else -30.0
                        p = float(1 / (1 + np.exp(n_ - y_))); break
            cache.put(dict(trace_id=r.trace_id, text=d, final=fin, match_flag=flag, p_match=p, n_lines=len(re.findall(r"L\d+\s*\|", d)),
                           cut=int(o.outputs[0].finish_reason == "length"), cache_key="star"))
        cache.flush(); t_chunks.append(time.time() - t1); done_now += len(rows)
        print(f"[infer] +{done_now} rows ({len(cache.rows)}/{len(df)} total) | {t_chunks[-1] / len(rows):.2f} s/img | elapsed {(time.time() - T0) / 60:.1f} min", flush=True)
    print(f"[infer] done this run: {done_now} rows | total cached {len(cache.rows)}/{len(df)} | {(time.time() - T0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    SCRIPT_T0 = time.time()
    main()
