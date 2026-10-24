"""Reader training on the DGX Spark (bf16 LoRA, plain HF + PEFT, SDPA) — also runs on CPU in --smoke mode for dry runs.

Learns image -> gold "L# | ..." transcript + "FINAL | <student answer>" + "MATCH | YES/NO", and an fp32 76-way classification
head on the hidden state of the last prompt token (image-aware root-code member). Jobs:
  rf0 | rf1 | rf2 : train on the other two thirds (rfold split, seed 7), then transcribe + score the held-out third (OOF)
  star            : train on all 1,500 rows (the model used for test inference)

  python train_reader.py --job rf0 --data /path/competition_data --model Qwen/Qwen3-VL-8B-Instruct --out results
  python train_reader.py --job rf0 --smoke 4 --model models/qwen3-vl-2b-instruct --max-pixels 65536     # CPU dry run
"""
from __future__ import annotations

import argparse, json, math, os, re, sys, time, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import map3, top3_from_proba  # noqa: E402
from answers import answers_match, is_comment_line  # noqa: E402

MIN_PIXELS = 256 * 32 * 32
PROMPT = ("Transcribe this Indonesian student's handwritten maths working EXACTLY as written, line by line, in the format \"L1 | ...\". "
          "Keep every mistake; never solve or correct anything; use simple LaTeX for fractions, powers and roots; write crossed-out text as "
          "[crossed out: ...] and describe drawings or tables in [brackets]. After the lines write \"FINAL | <the student's final answer exactly as "
          "written, or ?>\" and then \"MATCH | YES\" if that final answer equals the answer key, else \"MATCH | NO\".\n"
          "Grade {g} | Topic: {topic}\nQuestion: {q}\nAnswer key: {key}")


# ----------------------------------------------------------------------------- data helpers
def rfold_split(train: pd.DataFrame) -> np.ndarray:
    from sklearn.model_selection import StratifiedKFold
    vc = train.root_code.value_counts(); strat = train.root_code.where(train.root_code.map(vc) >= 3, "RARE")
    rf = np.zeros(len(train), int)
    for k, (_, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=7).split(train, strat)):
        rf[va] = k
    return rf


def gold_final(t) -> str:
    lines = [l for l in str(t).splitlines() if l.strip()]
    for l in reversed(lines):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip(); s2 = re.sub(r"\[.*?\]", "", s).strip()
        if s2 and not is_comment_line(s2):
            return s2[:80]
    return "?"


def target_text(r) -> str:
    match = "YES" if str(r.final_answer_correct).lower() in ("true", "1") else "NO"
    return f"{str(r.transcription_steps).strip()[:1400]}\nFINAL | {gold_final(r.transcription_steps)}\nMATCH | {match}"


def strip_notes(t) -> str:
    t = re.sub(r"\[[^\]]*\]", " ", str(t)); t = re.sub(r"^\s*L\d+\s*\|\s*", "", t, flags=re.M)
    t = re.sub(r"^(FINAL|MATCH)\s*\|.*$", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip().lower()


def cer(pred, gold) -> float:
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


def user_msg(r):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(g=r.grade, topic=r.topic_name, q=str(r.question_text)[:600], key=r.correct_answer)}]}]


# ----------------------------------------------------------------------------- model
def load_base(model_dir, device, dtype, max_pixels):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(model_dir)
    ip = proc.image_processor; ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": max_pixels}
    if hasattr(ip, "min_pixels"): ip.min_pixels, ip.max_pixels = MIN_PIXELS, max_pixels
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, attn_implementation="sdpa")
    model.to(device)
    return model, proc


class Head(__import__("torch").nn.Module):
    def __init__(self, hidden, n_classes, prior_logits=None):
        import torch
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden); self.drop = torch.nn.Dropout(0.1); self.fc = torch.nn.Linear(hidden, n_classes)
        torch.nn.init.normal_(self.fc.weight, std=0.1 / math.sqrt(hidden))
        if prior_logits is not None:
            with torch.no_grad():
                self.fc.bias.copy_(torch.as_tensor(prior_logits, dtype=torch.float32))

    def forward(self, h):
        return self.fc(self.drop(self.norm(h.float())))


def last_prompt_hidden(out, p_len):
    """hidden state of the last prompt token (batch 1, no padding): shape (1, hidden)."""
    return out.hidden_states[-1][:, p_len - 1, :]


# ----------------------------------------------------------------------------- inference (shared with infer_reader.py)
def transcribe(model, head, proc, rows, img_dir, out_csv, out_npy, classes, device, dtype, max_pixels, bs=4, max_new=400, resume=True, log_every=10):
    import torch
    done, head_logits = {}, {}
    if resume and os.path.exists(out_csv) and os.path.exists(out_npy + ".partial.npz"):
        d = pd.read_csv(out_csv); done = {r["trace_id"]: r for r in d.to_dict("records")}
        z = np.load(out_npy + ".partial.npz"); head_logits = dict(zip(z["ids"], z["logits"]))
        print(f"  resuming {len(done)} rows", flush=True)
    tok = proc.tokenizer
    yes_ids = [t for t in (tok.convert_tokens_to_ids("YES"), tok.convert_tokens_to_ids("ĠYES")) if isinstance(t, int) and t != tok.unk_token_id]
    no_ids = [t for t in (tok.convert_tokens_to_ids("NO"), tok.convert_tokens_to_ids("ĠNO")) if isinstance(t, int) and t != tok.unk_token_id]
    model.eval(); todo = [r for r in rows.itertuples() if r.trace_id not in done]; t0 = time.time()
    autocast = torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    for i in range(0, len(todo), bs):
        b = todo[i:i + bs]
        texts = [proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True) for r in b]
        imgs = [load_image(f"{img_dir}/{r.image_file}", max_pixels) for r in b]
        with torch.no_grad():
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(device)
            with autocast:
                fwd = model(**inp, output_hidden_states=True)
                hl = head(fwd.hidden_states[-1][:, -1, :]).float().cpu().numpy() if head is not None else np.zeros((len(b), len(classes)), np.float32)
                out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
            gen = out[:, inp["input_ids"].shape[1]:]
            dec = proc.batch_decode(gen, skip_special_tokens=True)
            pm = []
            for j, (r, d) in enumerate(zip(b, dec)):
                k = d.find("MATCH |")
                if k < 0 or not yes_ids or not no_ids:
                    pm.append(float("nan")); continue
                e = proc(text=[texts[j] + d[:k + len("MATCH |")]], images=[imgs[j]], return_tensors="pt").to(device)
                with autocast:
                    lg = model(**e).logits[0, -1].float()
                pm.append(float(torch.sigmoid(torch.logsumexp(lg[yes_ids], 0) - torch.logsumexp(lg[no_ids], 0))))
        for j, (r, d, p) in enumerate(zip(b, dec, pm)):
            m = re.search(r"FINAL\s*\|\s*(.+)", d); fin = m.group(1).strip() if m else ""
            mm = re.search(r"MATCH\s*\|\s*(YES|NO)", d)
            done[r.trace_id] = dict(trace_id=r.trace_id, text=d, final=fin, match_flag=mm.group(1) if mm else "", p_match=p,
                                    n_lines=len(re.findall(r"L\d+\s*\|", d)), cut=int(gen.shape[1] >= max_new))
            head_logits[r.trace_id] = hl[j]
        pd.DataFrame(list(done.values())).to_csv(out_csv, index=False)
        ids = list(head_logits); np.savez(out_npy + ".partial.npz", ids=np.array(ids), logits=np.stack([head_logits[t] for t in ids]))
        if (i // bs) % log_every == 0:
            el = time.time() - t0; n = i + len(b)
            print(f"  {n}/{len(todo)} {el / n:.2f} s/img ETA {el / n * (len(todo) - n) / 60:.1f} min", flush=True)
    df = pd.DataFrame(list(done.values())).set_index("trace_id").loc[rows.trace_id].reset_index()
    H = np.stack([head_logits[t] for t in rows.trace_id]); np.save(out_npy, H.astype(np.float32))
    df.to_csv(out_csv, index=False)
    return df, H


# ----------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["rf0", "rf1", "rf2", "star"])
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--adapters", default=str(ROOT / "adapters"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--head-weight", type=float, default=0.5)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--max-pixels", type=int, default=768 * 768)
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--bs-infer", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="use N train rows, 1 epoch, 2 eval rows (CPU dry run)")
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    from peft import LoraConfig, get_peft_model, PeftModel
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"; dtype = torch.bfloat16 if device == "cuda" else torch.float32
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True); adir = pathlib.Path(a.adapters) / a.job; adir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train = pd.read_csv(f"{a.data}/train.csv"); tax = pd.read_csv(f"{a.data}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}
    train["rfold"] = rfold_split(train)
    if a.job == "star":
        tr, ho = train, train.iloc[:0]
    else:
        k = int(a.job[-1]); tr, ho = train[train.rfold != k], train[train.rfold == k]
    if a.smoke:
        tr, ho = tr.head(a.smoke), ho.head(2); a.epochs = 1; a.ga = min(a.ga, 2)
    print(f"[{a.job}] device {device} dtype {dtype} | train {len(tr)} held-out {len(ho)} | model {a.model}", flush=True)
    model, proc = load_base(a.model, device, dtype, a.max_pixels)
    hidden = model.config.text_config.hidden_size if hasattr(model.config, "text_config") else model.config.hidden_size
    print(f"[{a.job}] loaded in {time.time() - t0:.0f}s | hidden {hidden}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    # head bias = log class frequencies of the training rows (smoothed)
    freq = np.bincount(tr.root_code.map(c2i), minlength=len(classes)) + 0.5
    head = None if a.no_head else Head(hidden, len(classes), np.log(freq / freq.sum())).to(device)
    start_epoch = 0
    if (adir / "epoch.json").exists():
        start_epoch = json.load(open(adir / "epoch.json"))["epoch"]
        model = PeftModel.from_pretrained(model, str(adir), is_trainable=True)
        if head is not None and (adir / "head.pt").exists():
            head.load_state_dict(torch.load(adir / "head.pt", map_location=device))
        print(f"[{a.job}] resumed after epoch {start_epoch}", flush=True)
    else:
        cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], exclude_modules=r".*(visual|vision|merger).*")
        model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    lora_params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": lora_params, "lr": a.lr}] + ([{"params": list(head.parameters()), "lr": a.head_lr}] if head is not None else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(tr) / a.ga); total = max(1, steps_per_epoch * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))
    for _ in range(start_epoch * steps_per_epoch):
        sched.step()
    ce_head = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    autocast = torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" else torch.autocast(device_type="cpu", enabled=False)
    nans, log = 0, []
    for ep in range(start_epoch, a.epochs):
        model.train(); order = rng.permutation(len(tr)); t1 = time.time(); losses, hlosses = [], []
        for i, idx in enumerate(order):
            r = tr.iloc[idx]
            msgs = user_msg(r) + [{"role": "assistant", "content": [{"type": "text", "text": target_text(r)}]}]
            full = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt = proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True)
            img = load_image(f"{a.data}/images/train/{r.image_file}", a.max_pixels)
            enc = proc(text=[full], images=[img], return_tensors="pt")
            p_len = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
            labels = enc["input_ids"].clone(); labels[:, :p_len] = -100
            enc = {kk: v.to(device) for kk, v in enc.items()}
            with autocast:
                fwd = model(**enc, labels=labels.to(device), output_hidden_states=head is not None)
                loss = fwd.loss
                if head is not None:
                    hl = head(last_prompt_hidden(fwd, p_len))
                    hloss = ce_head(hl, torch.tensor([c2i[r.root_code]], device=device))
                    loss = loss + a.head_weight * hloss; hlosses.append(hloss.item())
            if not torch.isfinite(loss):
                nans += 1; opt.zero_grad(set_to_none=True); continue
            (loss / a.ga).backward(); losses.append(fwd.loss.item())
            if (i + 1) % a.ga == 0 or i == len(order) - 1:
                gn = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0).item()
                if not math.isfinite(gn): nans += 1
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                step = (i + 1) // a.ga
                if step % 10 == 0 or a.smoke:
                    el = time.time() - t1
                    mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
                    print(f"[{a.job}] ep {ep} step {step}/{steps_per_epoch} lm {np.mean(losses[-a.ga * 10:]):.3f} head {np.mean(hlosses[-a.ga * 10:]) if hlosses else 0:.3f} "
                          f"gnorm {gn:.2f} nans {nans} | {el / (i + 1):.2f} s/sample | tokens {enc['input_ids'].shape[1]} | ETA epoch {el / (i + 1) * (len(order) - i - 1) / 60:.0f} min | peak {mem:.1f} GB", flush=True)
        model.save_pretrained(str(adir))
        if head is not None: torch.save(head.state_dict(), adir / "head.pt")
        json.dump({"epoch": ep + 1, "lm_loss": float(np.mean(losses[-50:])), "nans": nans, "classes": classes, "hidden": hidden, "model": a.model, "max_pixels": a.max_pixels},
                  open(adir / "epoch.json", "w"))
        log.append(dict(epoch=ep + 1, lm_loss=float(np.mean(losses)), head_loss=float(np.mean(hlosses)) if hlosses else None, s_per_sample=(time.time() - t1) / len(order)))
        print(f"[{a.job}] epoch {ep + 1} done: lm {np.mean(losses):.3f} | {(time.time() - t1) / 60:.1f} min", flush=True)
    json.dump(dict(job=a.job, log=log, nans=nans, args=vars(a)), open(adir / "train_log.json", "w"), indent=1)
    model.gradient_checkpointing_disable()
    if len(ho):
        d, H = transcribe(model, head, proc, ho, f"{a.data}/images/train", str(out / f"reader_oof_{a.job}.csv"), str(out / f"head_oof_{a.job}.npy"),
                          classes, device, dtype, a.max_pixels, bs=a.bs_infer, max_new=a.max_new)
        d = d.merge(ho[["trace_id", "transcription_steps", "final_answer_correct", "correct_answer", "root_code"]], on="trace_id")
        d["cer"] = [cer(t, g) for t, g in zip(d.text, d.transcription_steps)]
        fac = d.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
        sym = np.array([answers_match(f, k) for f, k in zip(d.final.fillna(""), d.correct_answer)])
        P = np.exp(H - H.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        rep = dict(job=a.job, n=len(d), cer_mean=float(d.cer.mean()), cer_median=float(d.cer.median()), flag_acc=float(((d.match_flag == "YES") == fac).mean()),
                   pmatch_acc=float(((d.p_match > 0.5) == fac).mean()), sym_exact_acc=float(((sym == 2) == fac).mean()), cut=float(d.cut.mean()),
                   head_map3=map3(d.root_code, top3_from_proba(P, classes)) if head is not None else None, minutes=(time.time() - t0) / 60)
        json.dump(rep, open(out / f"reader_oof_{a.job}_report.json", "w"), indent=1); print(f"[{a.job}] OOF report {json.dumps(rep)}", flush=True)
    print(f"[{a.job}] finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
