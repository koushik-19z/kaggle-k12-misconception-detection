"""Shared reader code for the DGX pipeline: prompt, targets, image loading, base model + head, HF / vLLM transcription, head logits.

The reader is Qwen3-VL-8B-Instruct + a bf16 LoRA that emits the gold-style transcript ("L# | ..." lines with [bracket notes]),
then "FINAL | <student's final answer>" and "MATCH | YES/NO", plus a 76-way head on the last prompt token (image-aware root-code member).
Prompt and target format are identical to the Kaggle reader (kernels/reader_train) so adapters and transcripts are interchangeable.
"""
from __future__ import annotations

import math, os, re, sys, time, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from answers import is_comment_line  # noqa: E402

MIN_PIXELS = 256 * 32 * 32
PROMPT = ("Transcribe this Indonesian student's handwritten maths working EXACTLY as written, line by line, in the format \"L1 | ...\". "
          "Keep every mistake; never solve or correct anything; use simple LaTeX for fractions, powers and roots; write crossed-out text as "
          "[crossed out: ...] and describe drawings or tables in [brackets]. After the lines write \"FINAL | <the student's final answer exactly as "
          "written, or ?>\" and then \"MATCH | YES\" if that final answer equals the answer key, else \"MATCH | NO\".\n"
          "Grade {g} | Topic: {topic}\nQuestion: {q}\nAnswer key: {key}")


# ----------------------------------------------------------------------------- data helpers
def load_classes(data_dir) -> list[str]:
    tax = pd.read_csv(f"{data_dir}/taxonomy_v1.csv")
    return sorted(set(tax.id) | {"NONE"})


def rfold_split(train: pd.DataFrame) -> np.ndarray:
    """3-fold reader split (seed 7), the same as src/prepare.py and the Kaggle reader."""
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


def parse_reader(d: str) -> tuple[str, str]:
    m = re.search(r"FINAL\s*\|\s*(.+)", d); fin = m.group(1).strip() if m else ""
    mm = re.search(r"MATCH\s*\|\s*(YES|NO)", d)
    return fin, (mm.group(1) if mm else "")


def snap_size(w, h, max_pixels, min_pixels=MIN_PIXELS, factor=32):
    """Qwen-VL smart_resize: sides are multiples of factor (Qwen3-VL: patch 16 x merge 2) with min_pixels <= w*h <= max_pixels."""
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return wb, hb


def load_image(path, max_pixels):
    """EXIF-corrected RGB image already at its final model resolution, so every consumer (HF training / head / generate and vLLM,
    whose processor defaults differ) sees identical pixels: the processors' own smart_resize is then a no-op."""
    from PIL import Image, ImageOps
    im = Image.open(path)
    s = math.sqrt(max_pixels / (im.width * im.height))
    if s < 1:
        im.draft("RGB", (int(im.width * s), int(im.height * s)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    size = snap_size(im.width, im.height, max_pixels)
    return im if im.size == size else im.resize(size, Image.BICUBIC)


def user_msg(r):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(g=r.grade, topic=r.topic_name, q=str(r.question_text)[:600], key=r.correct_answer)}]}]


def image_dir(data_dir, split) -> str:
    return f"{data_dir}/images/{split}"


# ----------------------------------------------------------------------------- model
def load_base(model_dir, device, dtype, max_pixels):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(model_dir)
    ip = proc.image_processor; ip.size = {"shortest_edge": MIN_PIXELS, "longest_edge": max_pixels}
    if hasattr(ip, "min_pixels"): ip.min_pixels, ip.max_pixels = MIN_PIXELS, max_pixels
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_dir, dtype=dtype, attn_implementation="sdpa")
    model.to(device)
    return model, proc


def hidden_size(model) -> int:
    cfg = model.config
    return cfg.text_config.hidden_size if hasattr(cfg, "text_config") else cfg.hidden_size


def make_head(hidden, n_classes, prior_logits=None):
    import torch

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(hidden); self.drop = torch.nn.Dropout(0.1); self.fc = torch.nn.Linear(hidden, n_classes)
            torch.nn.init.normal_(self.fc.weight, std=0.1 / math.sqrt(hidden))
            if prior_logits is not None:
                with torch.no_grad():
                    self.fc.bias.copy_(torch.as_tensor(prior_logits, dtype=torch.float32))

        def forward(self, h):
            return self.fc(self.drop(self.norm(h.float())))

    return Head()


def load_adapter(adapter_dir, device, dtype, base_model=None):
    """Base model + LoRA adapter + head from a reader_train.py adapter folder (epoch.json holds model, classes, max_pixels)."""
    import json, torch
    from peft import PeftModel
    meta = json.load(open(pathlib.Path(adapter_dir) / "epoch.json"))
    model, proc = load_base(base_model or meta["model"], device, dtype, meta["max_pixels"])
    model = PeftModel.from_pretrained(model, str(adapter_dir)); model.eval()
    head = None
    if (pathlib.Path(adapter_dir) / "head.pt").exists():
        head = make_head(meta["hidden"], len(meta["classes"])).to(device)
        head.load_state_dict(torch.load(pathlib.Path(adapter_dir) / "head.pt", map_location=device)); head.eval()
    return model, head, proc, meta


def autocast_ctx(device, dtype):
    import torch
    return torch.autocast(device_type="cuda", dtype=dtype) if device == "cuda" else torch.autocast(device_type="cpu", enabled=False)


# ----------------------------------------------------------------------------- head logits only (one prefill per row, no generation)
def head_logits(model, head, proc, rows, img_dir, device, dtype, max_pixels, bs=8) -> np.ndarray:
    import torch
    H = np.zeros((len(rows), head.fc.out_features), np.float32); t0 = time.time()
    rl = list(rows.itertuples())
    for i in range(0, len(rl), bs):
        b = rl[i:i + bs]
        texts = [proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True) for r in b]
        imgs = [load_image(f"{img_dir}/{r.image_file}", max_pixels) for r in b]
        with torch.no_grad(), autocast_ctx(device, dtype):
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(device)
            out = model(**inp, output_hidden_states=True)
            H[i:i + len(b)] = head(out.hidden_states[-1][:, -1, :]).float().cpu().numpy()   # left padding: last position = last prompt token
        if (i // bs) % 25 == 0:
            n = i + len(b); el = time.time() - t0
            print(f"  head {n}/{len(rl)} {el / n:.2f} s/img ETA {el / n * (len(rl) - n) / 60:.1f} min", flush=True)
    return H


# ----------------------------------------------------------------------------- HF generation (fallback; slow but dependency-free)
def hf_transcribe(model, proc, rows, img_dir, out_csv, device, dtype, max_pixels, bs=4, max_new=400):
    import torch
    done = {}
    if os.path.exists(out_csv):
        d = pd.read_csv(out_csv); done = {r["trace_id"]: r for r in d.to_dict("records")}
        print(f"  resuming {len(done)} rows", flush=True)
    tok = proc.tokenizer
    yes_ids = [t for t in (tok.convert_tokens_to_ids("YES"), tok.convert_tokens_to_ids("ĠYES")) if isinstance(t, int) and t != tok.unk_token_id]
    no_ids = [t for t in (tok.convert_tokens_to_ids("NO"), tok.convert_tokens_to_ids("ĠNO")) if isinstance(t, int) and t != tok.unk_token_id]
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos if eos is not None else tok.eos_token_id])
    model.eval(); todo = [r for r in rows.itertuples() if r.trace_id not in done]; t0 = time.time()
    for i in range(0, len(todo), bs):
        b = todo[i:i + bs]
        texts = [proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True) for r in b]
        imgs = [load_image(f"{img_dir}/{r.image_file}", max_pixels) for r in b]
        with torch.no_grad(), autocast_ctx(device, dtype):
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(device)
            out = model.generate(**inp, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05)
            gen = out[:, inp["input_ids"].shape[1]:]
            dec = proc.batch_decode(gen, skip_special_tokens=True)
            pm = []
            for j, d in enumerate(dec):
                k = d.find("MATCH |")
                if k < 0 or not yes_ids or not no_ids:
                    pm.append(float("nan")); continue
                e = proc(text=[texts[j] + d[:k + len("MATCH |")]], images=[imgs[j]], return_tensors="pt").to(device)
                lg = model(**e).logits[0, -1].float()
                pm.append(float(torch.sigmoid(torch.logsumexp(lg[yes_ids], 0) - torch.logsumexp(lg[no_ids], 0))))
        for r, d, p, g in zip(b, dec, pm, gen):
            fin, flag = parse_reader(d)
            done[r.trace_id] = dict(trace_id=r.trace_id, text=d, final=fin, match_flag=flag, p_match=p,
                                    n_lines=len(re.findall(r"L\d+\s*\|", d)), cut=int(not any(int(x) in eos for x in g)))
        pd.DataFrame(list(done.values())).to_csv(out_csv, index=False)
        if (i // bs) % 10 == 0:
            el = time.time() - t0; n = i + len(b)
            print(f"  {n}/{len(todo)} {el / n:.2f} s/img ETA {el / n * (len(todo) - n) / 60:.1f} min", flush=True)
    df = pd.DataFrame(list(done.values())).set_index("trace_id").loc[rows.trace_id].reset_index()
    df.to_csv(out_csv, index=False)
    return df


# ----------------------------------------------------------------------------- vLLM generation (+ LoRA): the fast path on the DGX
def vllm_transcribe(model_dir, adapter_dir, lora_rank, rows, img_dir, out_csv, max_pixels, max_new=400, chunk=256, max_num_seqs=64,
                    gpu_mem=0.80, seed=42, tp=1):
    """Resumable: rows already in out_csv are skipped; flushes after every chunk. P(YES) at the token after 'MATCH |' -> p_match."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoProcessor
    done = {}
    if os.path.exists(out_csv):
        done = {r["trace_id"]: r for r in pd.read_csv(out_csv).to_dict("records")}
    todo = rows[~rows.trace_id.isin(set(done))]
    print(f"[vllm] cached {len(done)} | todo {len(todo)}", flush=True)
    if len(todo):
        # images arrive at their final resolution from load_image() (snap_size), so vLLM's default processor bounds leave them untouched
        kw = dict(model=model_dir, dtype="bfloat16", tensor_parallel_size=tp, seed=seed, max_model_len=4096, max_num_seqs=max_num_seqs,
                  gpu_memory_utilization=gpu_mem, limit_mm_per_prompt={"image": 1, "video": 0}, max_logprobs=8)
        if adapter_dir:
            kw.update(enable_lora=True, max_lora_rank=lora_rank, max_loras=1)
        t = time.time(); llm = LLM(**kw); print(f"[vllm] engine up in {time.time() - t:.0f}s (lora={bool(adapter_dir)})", flush=True)
        proc = AutoProcessor.from_pretrained(model_dir); tok = proc.tokenizer
        yes_ids = {t for t in (tok.convert_tokens_to_ids("YES"), tok.convert_tokens_to_ids("ĠYES")) if isinstance(t, int)}
        no_ids = {t for t in (tok.convert_tokens_to_ids("NO"), tok.convert_tokens_to_ids("ĠNO")) if isinstance(t, int)}
        sp = SamplingParams(temperature=0.0, max_tokens=max_new, repetition_penalty=1.05, logprobs=8, seed=seed)
        lr = LoRARequest("reader", 1, str(adapter_dir)) if adapter_dir else None
        t1 = time.time(); n_done = 0
        for c in range(0, len(todo), chunk):
            part = todo.iloc[c:c + chunk]
            reqs = [{"prompt": proc.apply_chat_template(user_msg(r), tokenize=False, add_generation_prompt=True),
                     "multi_modal_data": {"image": load_image(f"{img_dir}/{r.image_file}", max_pixels)}} for r in part.itertuples()]
            outs = llm.generate(reqs, sp, lora_request=lr, use_tqdm=False)
            for r, o in zip(part.itertuples(), outs):
                d = o.outputs[0].text; fin, flag = parse_reader(d); p = float("nan")
                ids = list(o.outputs[0].token_ids); lps = o.outputs[0].logprobs or []
                for ti in range(len(ids)):
                    if (ids[ti] in yes_ids or ids[ti] in no_ids) and "MATCH" in tok.decode(ids[max(0, ti - 4):ti]) and ti < len(lps) and lps[ti]:
                        lp = lps[ti]; ly = [lp[t].logprob for t in yes_ids if t in lp]; ln = [lp[t].logprob for t in no_ids if t in lp]
                        y_ = np.logaddexp.reduce(ly) if ly else -30.0; n_ = np.logaddexp.reduce(ln) if ln else -30.0
                        p = float(1 / (1 + np.exp(n_ - y_))); break
                done[r.trace_id] = dict(trace_id=r.trace_id, text=d, final=fin, match_flag=flag, p_match=p,
                                        n_lines=len(re.findall(r"L\d+\s*\|", d)), cut=int(o.outputs[0].finish_reason == "length"))
            pd.DataFrame(list(done.values())).to_csv(out_csv, index=False); n_done += len(part)
            el = time.time() - t1
            print(f"[vllm] {n_done}/{len(todo)} {el / n_done:.2f} s/img ETA {el / n_done * (len(todo) - n_done) / 60:.1f} min", flush=True)
        del llm
    df = pd.DataFrame(list(done.values())).set_index("trace_id").loc[rows.trace_id].reset_index()
    df.to_csv(out_csv, index=False)
    return df
