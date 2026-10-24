# Reader smoke test (GPU T4 x2, internet ON): can Qwen3-VL-8B-Instruct be QLoRA-fine-tuned on a T4 (fp16, bitsandbytes nf4, plain HF+PEFT)
# to read the handwriting in the gold "L# | ..." format plus FINAL/MATCH lines, and how fast is it?
#   1. zero-shot transcription of 100 held-out rows -> CER (notes stripped), FINAL symbolic-match accuracy, s/img
#   2. QLoRA on 300 rows x 1 epoch (bs 1, GA 8): loss, grad-norm, NaN count, s/sample, peak VRAM
#   3. re-evaluate the same 100 rows -> CER / FINAL accuracy after fine-tuning
# Outputs: reader_smoke.json, eval_zeroshot.csv, eval_finetuned.csv, adapter/
import os, re, sys, glob, json, math, time, random, subprocess
import numpy as np, pandas as pd

SEED = 42
N_TRAIN, N_EVAL = 300, 100
MAX_PIXELS = 768 * 768
MIN_PIXELS = 256 * 32 * 32
LR, R, ALPHA = 1e-4, 16, 32
GA = 8
MAX_NEW = 400
WORK = "/kaggle/working"
random.seed(SEED); np.random.seed(SEED)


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


# ----------------------------------------------------------------------------- answer matching
def norm_ans(s):
    s = str(s).lower().strip()
    s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(left|right|text|mathrm|displaystyle|,|;|!)", "", s)
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace(":", "/")
    s = re.sub(r"(rp\.?|km|cm|m|kg|gram|g|liter|l|hari|buku|orang|siswa|unit|°|derajat|%)\b", "", s)
    s = re.sub(r"[\s\$\{\}\\]", "", s)
    s = re.sub(r"^(jadi|jawab(an)?|maka|hasil(nya)?)[:=]?", "", s)
    s = re.sub(r"^[a-z]\=", "", s)
    s = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", s)
    s = s.replace(",", ".").rstrip(".")
    return s


def to_num(s):
    try:
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return float(s)
        m = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?", s)
        if m:
            return float(m.group(1)) / float(m.group(2))
    except Exception:
        return None
    return None


def sym_match(student, key):
    a, b = norm_ans(student), norm_ans(key)
    if not a or a in {"?", "none"}:
        return 0
    if a == b or a.endswith("=" + b):
        return 1
    na, nb = to_num(a.split("=")[-1]), to_num(b)
    return int(na is not None and nb is not None and abs(na - nb) < 1e-6 * max(1, abs(nb)))


def gold_final(transcription):
    lines = [l for l in str(transcription).splitlines() if l.strip()]
    if not lines:
        return "?"
    last = re.sub(r"^\s*L\d+\s*\|\s*", "", lines[-1]).strip()
    last = re.sub(r"\[.*?\]", "", last).strip()
    return last[:80] if last else "?"


def strip_notes(t):
    t = re.sub(r"\[[^\]]*\]", " ", str(t))
    t = re.sub(r"^\s*L\d+\s*\|\s*", "", t, flags=re.M)
    t = re.sub(r"^(FINAL|MATCH)\s*\|.*$", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip().lower()


def cer(pred, gold):
    import difflib
    a, b = strip_notes(pred), strip_notes(gold)
    return 1.0 if not b else 1 - difflib.SequenceMatcher(None, a, b).ratio()


PROMPT = ("Transcribe this Indonesian student's handwritten maths working EXACTLY as written, line by line, in the format \"L1 | ...\". "
          "Keep every mistake; never solve or correct anything; use simple LaTeX for fractions, powers and roots; write crossed-out text as "
          "[crossed out: ...] and describe drawings or tables in [brackets]. After the lines write \"FINAL | <the student's final answer exactly as "
          "written, or ?>\" and then \"MATCH | YES\" if that final answer equals the answer key, else \"MATCH | NO\".\n"
          "Grade {g} | Topic: {topic}\nQuestion: {q}\nAnswer key: {key}")


def target_text(r):
    fin = gold_final(r.transcription_steps)
    match = "YES" if str(r.final_answer_correct).lower() in ("true", "1") else "NO"
    return f"{str(r.transcription_steps).strip()[:1400]}\nFINAL | {fin}\nMATCH | {match}"


def load_image(path):
    from PIL import Image, ImageOps
    im = Image.open(path)
    s = math.sqrt(MAX_PIXELS / (im.width * im.height))
    if s < 1:
        im.draft("RGB", (int(im.width * s), int(im.height * s)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    s = math.sqrt(MAX_PIXELS / (im.width * im.height))
    if s < 1:
        im = im.resize((max(32, int(im.width * s)), max(32, int(im.height * s))), Image.BICUBIC)
    return im


def main():
    import torch
    t0 = time.time()
    pip("bitsandbytes>=0.45", "peft>=0.14", "accelerate")
    import transformers, peft, bitsandbytes
    from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    print(f"transformers {transformers.__version__} | peft {peft.__version__} | bnb {bitsandbytes.__version__} | torch {torch.__version__}", flush=True)
    MODEL = find_local_model("qwen3_vl"); assert MODEL, "attach a Qwen3-VL-8B-Instruct model"
    DATA = find_data_dir(); print("MODEL:", MODEL, "| DATA:", DATA, flush=True)
    train = pd.read_csv(f"{DATA}/train.csv")
    rng = np.random.RandomState(SEED); perm = rng.permutation(len(train))
    ev = train.iloc[perm[:N_EVAL]].reset_index(drop=True); tr = train.iloc[perm[N_EVAL:N_EVAL + N_TRAIN]].reset_index(drop=True)
    print("eval", len(ev), "train", len(tr), flush=True)
    gm = np.array([sym_match(gold_final(t), k) for t, k in zip(train.transcription_steps, train.correct_answer)])
    fac = train.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
    print(f"[symbolic matcher on gold FINAL, all train] agreement with final_answer_correct {(gm.astype(bool) == fac).mean():.3f} "
          f"| recall {gm[fac].mean():.3f} | specificity {1 - gm[~fac].mean():.3f}", flush=True)

    proc = AutoProcessor.from_pretrained(MODEL)
    ip = proc.image_processor; ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}
    if hasattr(ip, "min_pixels"): ip.min_pixels, ip.max_pixels = MIN_PIXELS, MAX_PIXELS
    proc.tokenizer.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
                             llm_int8_skip_modules=["visual", "lm_head", "merger"])
    model = AutoModelForImageTextToText.from_pretrained(MODEL, quantization_config=bnb, dtype=torch.float16, device_map={"": 0}, attn_implementation="sdpa")
    print(f"loaded in {time.time() - t0:.0f}s | GPU mem {torch.cuda.memory_allocated(0) / 1e9:.2f} GB", flush=True)

    def user_msg(r):
        return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(g=r.grade, topic=r.topic_name, q=str(r.question_text)[:600], key=r.correct_answer)}]}]

    @torch.no_grad()
    def evaluate(tag, bs=4):
        model.eval(); recs = []; t1 = time.time()
        rows = list(ev.itertuples())
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]
            texts = [proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True) for r in b]
            imgs = [load_image(f"{DATA}/images/train/{r.image_file}") for r in b]
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(model.device)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.05)
            dec = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, d in zip(b, dec):
                m = re.search(r"FINAL\s*\|\s*(.+)", d); fin = m.group(1).strip() if m else ""
                mm = re.search(r"MATCH\s*\|\s*(YES|NO)", d); mt = mm.group(1) if mm else ""
                recs.append(dict(trace_id=r.trace_id, text=d, cer=cer(d, r.transcription_steps), final=fin, sym=sym_match(fin, r.correct_answer),
                                 match_flag=mt, fac=str(r.final_answer_correct).lower() in ("true", "1"), n_lines=len(re.findall(r"L\d+\s*\|", d)),
                                 cut=len(out[0]) - inp["input_ids"].shape[1] >= MAX_NEW))
            if i == 0:
                print(f"  first output:\n{dec[0][:500]}", flush=True)
        dt = time.time() - t1
        d = pd.DataFrame(recs); d.to_csv(f"{WORK}/eval_{tag}.csv", index=False)
        sym_acc = (d.sym.astype(bool) == d.fac).mean(); flag_acc = ((d.match_flag == "YES") == d.fac).mean()
        print(f"[EVAL {tag}] {dt / len(ev):.2f} s/img (bs {bs}) | CER mean {d.cer.mean():.3f} median {d.cer.median():.3f} | FINAL found {(d.final != '').mean():.2f} | "
              f"symbolic-match acc {sym_acc:.3f} | MATCH-flag acc {flag_acc:.3f} | line-format {(d.n_lines > 0).mean():.2f} | cut {d.cut.mean():.2f} | "
              f"peak mem {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB", flush=True)
        return dict(s_per_img=dt / len(ev), cer_mean=float(d.cer.mean()), cer_median=float(d.cer.median()), sym_acc=float(sym_acc), flag_acc=float(flag_acc))

    summary = {"zeroshot": evaluate("zeroshot")}

    # ------------------------------------------------------------------ QLoRA training (plain HF + PEFT, fp16 autocast + GradScaler)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    cfg = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=targets,
                     exclude_modules=r".*(visual|vision|merger).*")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12)
    n_steps = math.ceil(len(tr) / GA); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 3) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / n_steps))))
    model.train(); torch.cuda.reset_peak_memory_stats(0)
    losses, gnorms, nans, t1 = [], [], 0, time.time()
    order = rng.permutation(len(tr))
    for k, idx in enumerate(order):
        r = tr.iloc[idx]
        msgs = user_msg(r) + [{"role": "assistant", "content": [{"type": "text", "text": target_text(r)}]}]
        full = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt = proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True)
        img = load_image(f"{DATA}/images/train/{r.image_file}")
        enc = proc(text=[full], images=[img], return_tensors="pt")
        p_len = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
        labels = enc["input_ids"].clone(); labels[:, :p_len] = -100
        enc = {kk: v.to(model.device) for kk, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(**enc, labels=labels.to(model.device)).loss / GA
        if not torch.isfinite(loss):
            nans += 1; opt.zero_grad(set_to_none=True); continue
        scaler.scale(loss).backward(); losses.append(loss.item() * GA)
        if (k + 1) % GA == 0 or k == len(order) - 1:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item()
            gnorms.append(gn)
            if not math.isfinite(gn): nans += 1
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step = (k + 1) // GA
            if step % 5 == 0 or step == 1:
                el = time.time() - t1
                print(f"  step {step}/{n_steps} loss {np.mean(losses[-GA:]):.3f} gnorm {gn:.2f} scale {scaler.get_scale():.0f} | {el / (k + 1):.2f} s/sample | "
                      f"tokens {enc['input_ids'].shape[1]} | peak {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB", flush=True)
    train_time = time.time() - t1
    summary["train"] = dict(samples=len(tr), s_per_sample=train_time / len(tr), loss_first=float(np.mean(losses[:16])), loss_last=float(np.mean(losses[-16:])),
                            nan_events=nans, peak_gb=torch.cuda.max_memory_allocated(0) / 1e9, gnorm_median=float(np.median(gnorms)))
    print("[TRAIN]", json.dumps(summary["train"]), flush=True)
    model.save_pretrained(f"{WORK}/adapter")
    model.gradient_checkpointing_disable()
    summary["finetuned"] = evaluate("finetuned")
    json.dump(summary, open(f"{WORK}/reader_smoke.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summary, indent=1), f"| total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
