# Smoke test 1 (GPU T4 x2, internet ON for the vllm wheel): how well does Qwen3.5-9B zero-shot
#   (a) READ the handwriting (CER vs gold transcription at 768^2 vs 1024^2 pixels, throughput, truncation),
#   (b) CHECK the final answer against the key (accuracy vs final_answer_correct; regex vs VLM yes/no),
#   (c) DIAGNOSE from text (MAP@3 on gold transcription vs on its own OCR, with same-question few-shot + prior candidates)?
# Outputs: ocr_*.csv, diag_*.csv, summary.json in /kaggle/working. ~150 train rows, target < 1.5 h.
import os, re, sys, glob, json, math, time, random, subprocess, importlib.util
import numpy as np, pandas as pd

N_SAMPLE = 150
SEED = 42
MAX_NEW_TOK = 400
VLLM_VERSION = "vllm==0.31.0"
VLLM_MAX_SEQS = 24
WORK = "/kaggle/working"
random.seed(SEED); np.random.seed(SEED)

# NOTE: vLLM spawns worker processes that re-import this file, so all top-level work lives in main() (see bottom).
# ----------------------------------------------------------------------------- model + vllm setup (as in the public LB 0.597 baseline)
def find_local_model(model_type, root="/kaggle/input", max_depth=7):
    for depth in range(1, max_depth + 1):
        for cfg in sorted(glob.glob(os.path.join(root, *["*"] * depth, "config.json"))):
            try:
                if json.load(open(cfg)).get("model_type") == model_type:
                    return os.path.dirname(cfg)
            except Exception:
                pass
    return None

def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)

def setup_vllm():
    global gpus, DRIVER_CUDA
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    print("GPUs:", gpus, flush=True)
    drv = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    DRIVER_CUDA = (int(drv.group(1)), int(drv.group(2))) if drv else None
    print("driver CUDA", DRIVER_CUDA, flush=True)
    if importlib.util.find_spec("vllm") is None:
        whl = next((p for d in range(1, 7) for p in glob.glob("/kaggle/input/" + "*/" * d + "vllm-*.whl")), None)
        if whl:
            args = ["--no-index", "--find-links", os.path.dirname(whl), VLLM_VERSION]
        elif DRIVER_CUDA and DRIVER_CUDA[0] < 13:
            v = VLLM_VERSION.split("==")[-1]
            args = [f"https://github.com/vllm-project/vllm/releases/download/v{v}/vllm-{v}+cu129-cp38-abi3-manylinux_2_28_x86_64.whl",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu129"]
        else:
            args = [VLLM_VERSION]
        print("installing vllm:", args[0], flush=True)
        pip(*args)
    for mod in ["torchaudio", "torchcodec"]:
        if importlib.util.find_spec(mod) is None:
            continue
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True)
        if r.returncode:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", mod], check=True)

def find_data_dir():
    c = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "taxonomy_v1.csv"))]
    return os.path.dirname(c[0])

def load_data():
    global DATA, train, tax, TAX, CLASSES, C2I
    DATA = find_data_dir(); print("DATA:", DATA)
    train = pd.read_csv(f"{DATA}/train.csv"); tax = pd.read_csv(f"{DATA}/taxonomy_v1.csv")
    TAX = {r.id: f"{r['name']}: {r.description}" for _, r in tax.iterrows()}
    TAX["NONE"] = "No major misconception: the working and final answer are correct (minor notation slips allowed)."
    train["fac"] = train.final_answer_correct.astype(str).str.lower().isin(["true", "1"])
    CLASSES = sorted(train.root_code.unique()); C2I = {c: i for i, c in enumerate(CLASSES)}
    # stratified sample: 50 NONE + 100 non-NONE
    rng = np.random.RandomState(SEED)
    none_idx = rng.choice(train.index[train.root_code == "NONE"], 50, replace=False)
    err_idx = rng.choice(train.index[train.root_code != "NONE"], N_SAMPLE - 50, replace=False)
    S = train.loc[np.concatenate([none_idx, err_idx])].copy().reset_index(drop=True)
    print("sample:", len(S), "| NONE", (S.root_code == "NONE").sum(), "| with q-image", S.question_image_file.notna().sum(), flush=True)
    return S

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

# ----------------------------------------------------------------------------- engine
def load_vllm(max_pixels):
    from vllm import LLM
    from transformers import AutoProcessor
    llm = LLM(model=VLM_ID, dtype="half", tensor_parallel_size=len(gpus), seed=SEED, max_model_len=6144, max_num_seqs=VLLM_MAX_SEQS,
              gpu_memory_utilization=0.90, enforce_eager=False, limit_mm_per_prompt={"image": 2, "video": 0},
              mm_processor_kwargs={"min_pixels": 256 * 32 * 32, "max_pixels": max_pixels}, mamba_ssm_cache_dtype="float32")
    proc = AutoProcessor.from_pretrained(VLM_ID)
    ip = proc.image_processor
    ip.size = {"shortest_edge": 256 * 32 * 32, "longest_edge": max_pixels}
    return llm, proc

def chat(proc, content):
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

def clean_gen(s):
    return re.sub(r"<think>.*?</think>", "", s, flags=re.S).replace("<think>", "").replace("</think>", "").strip()

OCR_PROMPT = """You are transcribing a photo of an Indonesian K-12 student's handwritten maths working.
The question was: {q}

Transcribe ONLY what the student wrote, verbatim, line by line, top to bottom, in this format:
L1 | ...
L2 | ...
Rules: keep the student's mistakes exactly as written (do NOT correct or solve anything); write maths in plain text or simple LaTeX;
mark crossed-out text as [crossed out: ...]; write [unclear] for illegible parts. If the photo is rotated, read it in its correct orientation. Output only the transcription."""

def strip_notes(t):
    t = re.sub(r"\[[^\]]*\]", " ", str(t))
    t = re.sub(r"^\s*L\d+\s*\|\s*", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip().lower()

def cer(pred, gold):
    import difflib
    a, b = strip_notes(pred), strip_notes(gold)
    if not b:
        return 1.0
    sm = difflib.SequenceMatcher(None, a, b)
    return 1 - sm.ratio()

def run_ocr(llm, proc, rows, max_pixels, tag):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOK, repetition_penalty=1.05, seed=SEED)
    reqs, imgs = [], []
    for r in rows.itertuples():
        im = load_image(f"{DATA}/images/train/{r.image_file}", max_pixels)
        content = [{"type": "image"}, {"type": "text", "text": OCR_PROMPT.format(q=str(r.question_text)[:600])}]
        reqs.append({"prompt": chat(proc, content), "multi_modal_data": {"image": im}})
    t1 = time.time()
    outs = llm.generate(reqs, sp, use_tqdm=False)
    dt = time.time() - t1
    res = pd.DataFrame({"trace_id": rows.trace_id.values, "ocr": [clean_gen(o.outputs[0].text) for o in outs],
                        "n_tok": [len(o.outputs[0].token_ids) for o in outs], "cut": [o.outputs[0].finish_reason == "length" for o in outs],
                        "prompt_tok": [len(o.prompt_token_ids) for o in outs]})
    res["cer"] = [cer(p, g) for p, g in zip(res.ocr, rows.transcription_steps)]
    res["line_fmt"] = res.ocr.str.match(r"^L\d+\s*\|")
    print(f"[OCR {tag}] {len(rows)} imgs in {dt:.0f}s = {dt / len(rows):.2f} s/img | prompt tok mean {res.prompt_tok.mean():.0f} | "
          f"CER mean {res.cer.mean():.3f} median {res.cer.median():.3f} | cut {res.cut.mean():.2f} | line-format {res.line_fmt.mean():.2f}", flush=True)
    res.to_csv(f"{WORK}/ocr_{tag}.csv", index=False)
    return res

# ----------------------------------------------------------------------------- answer check (VLM yes/no with letter log-probs)
ANS_PROMPT = """Look at the photo of the student's handwritten maths working.
Question: {q}
Answer key: {key}

Does the student's FINAL answer match the answer key (same value, allowing equivalent forms such as 0,5 = 1/2 = 0.5, with or without units)?
Reply with a single letter: A = yes, the final answer matches the key; B = no, it does not match (or no final answer is given)."""

def letter_ids(tok, letters):
    out = []
    for L in letters:
        out.append({t for t in (tok.convert_tokens_to_ids(L), tok.convert_tokens_to_ids("Ġ" + L)) if isinstance(t, int) and t != tok.unk_token_id})
    return out

def option_probs(lp, ids):
    s = []
    for tids in ids:
        v = [lp[t].logprob for t in tids if t in lp]
        s.append(np.logaddexp.reduce(v) if v else -np.inf)
    s = np.array(s)
    floor = (s[np.isfinite(s)].min() - 2.0) if np.isfinite(s).any() else 0.0
    s = np.where(np.isfinite(s), s, floor)
    e = np.exp(s - s.max()); return e / e.sum()

def run_answer_check(llm, proc, rows, max_pixels):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, seed=SEED)
    ids = letter_ids(proc.tokenizer, "AB")
    reqs = []
    for r in rows.itertuples():
        im = load_image(f"{DATA}/images/train/{r.image_file}", max_pixels)
        reqs.append({"prompt": chat(proc, [{"type": "image"}, {"type": "text", "text": ANS_PROMPT.format(q=str(r.question_text)[:600], key=r.correct_answer)}]),
                     "multi_modal_data": {"image": im}})
    t1 = time.time(); outs = llm.generate(reqs, sp, use_tqdm=False); dt = time.time() - t1
    p_yes = np.array([option_probs(o.outputs[0].logprobs[0], ids)[0] for o in outs])
    acc = ((p_yes > 0.5) == rows.fac.values).mean()
    print(f"[ANSWER-CHECK] {dt / len(rows):.2f} s/img | acc vs final_answer_correct = {acc:.3f} | "
          f"P(yes) mean when correct {p_yes[rows.fac.values].mean():.2f}, when wrong {p_yes[~rows.fac.values].mean():.2f}", flush=True)
    return p_yes

# ----------------------------------------------------------------------------- diagnosis from text (letter log-probs over candidates)
def question_prior(df_fit, a_q=8.0, a_t=16.0):
    K = len(CLASSES)
    g = np.bincount(df_fit.root_code.map(C2I), minlength=K) + 0.5; g = g / g.sum()
    topic = {t: (np.bincount(d.root_code.map(C2I), minlength=K) + a_t * g) / (len(d) + a_t) for t, d in df_fit.groupby("topic_name")}
    ques = {}
    for q, d in df_fit.groupby("question_id"):
        pt = topic.get(d.topic_name.iloc[0], g)
        ques[q] = (np.bincount(d.root_code.map(C2I), minlength=K) + a_q * pt) / (len(d) + a_q)
    return g, topic, ques

LETTERS = "ABCDEFGHIJKLMNOPQRST"
DIAG_PROMPT = """You are an experienced Indonesian maths teacher. Diagnose the ROOT misconception in a student's handwritten working: the wrong idea or wrong procedure that the rest of the working follows from (not necessarily the first slip). If the working is fully correct (only minor notation issues), the answer is NONE.

Question: {q}
Answer key: {key}
{fewshot}
Student's working (line-by-line transcription{ocr_note}):
{work}

Candidate root codes:
{options}

Reply with the single letter of the best candidate."""

def build_diag(proc, r, work, ocr_note, fewshot_rows, cands):
    fs = ""
    if len(fewshot_rows):
        fs = "\nOther students' workings on the SAME question, with their annotated root code:\n"
        for e in fewshot_rows.itertuples():
            expl = ""
            try:
                f = json.loads(e.misconceptions); root = [x for x in f if x.get("root")]
                if root: expl = f" ({root[0].get('text', '')[:160]})"
            except Exception:
                pass
            fs += f"--- example (root = {e.root_code}{expl}):\n{str(e.transcription_steps)[:700]}\n"
    options = "\n".join(f"{LETTERS[i]}. {c} — {TAX.get(c, '')[:220]}" for i, c in enumerate(cands))
    txt = DIAG_PROMPT.format(q=str(r.question_text)[:700], key=r.correct_answer, fewshot=fs, ocr_note=ocr_note, work=str(work)[:1500], options=options)
    return chat(proc, [{"type": "text", "text": txt}])

def run_diag(llm, proc, rows, work_col, tag, k_prior=8):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, seed=SEED)
    reqs, cand_list = [], []
    for r in rows.itertuples():
        fit = train[(train.trace_id != r.trace_id)]
        g, topic, ques = question_prior(fit)
        pq = ques.get(r.question_id, topic.get(r.topic_name, g))
        same_q = fit[fit.question_id == r.question_id].head(6)
        cands = [CLASSES[j] for j in np.argsort(-pq)[:k_prior]]
        for c in list(same_q.root_code) + ["NONE"]:
            if c not in cands: cands.append(c)
        cands = cands[:len(LETTERS)]
        cand_list.append(cands)
        reqs.append(build_diag(proc, r, getattr(r, work_col), "" if work_col == "transcription_steps" else ", produced by OCR and may contain reading errors", same_q, cands))
    ids_all = letter_ids(proc.tokenizer, LETTERS)
    t1 = time.time(); outs = llm.generate(reqs, sp, use_tqdm=False); dt = time.time() - t1
    recs, score, hit1 = [], 0.0, 0
    for r, o, cands in zip(rows.itertuples(), outs, cand_list):
        p = option_probs(o.outputs[0].logprobs[0], ids_all[:len(cands)])
        order = [cands[j] for j in np.argsort(-p)]
        top3 = order[:3]
        if r.root_code in top3: score += 1.0 / (top3.index(r.root_code) + 1)
        hit1 += top3[0] == r.root_code
        recs.append(dict(trace_id=r.trace_id, true=r.root_code, top3=" ".join(top3), in_cands=r.root_code in cands, p_top=float(p.max()), n_cands=len(cands),
                         prompt_tok=len(o.prompt_token_ids)))
    d = pd.DataFrame(recs); d.to_csv(f"{WORK}/diag_{tag}.csv", index=False)
    print(f"[DIAG {tag}] {dt / len(rows):.2f} s/row | prompt tok mean {d.prompt_tok.mean():.0f} | MAP@3 {score / len(rows):.4f} | top1 {hit1 / len(rows):.3f} | "
          f"true code among candidates {d.in_cands.mean():.3f}", flush=True)
    return score / len(rows)

# ----------------------------------------------------------------------------- run
def main():
    global VLM_ID
    t0 = time.time()
    VLM_ID = find_local_model("qwen3_5")
    assert VLM_ID, "attach shelterw/qwen3.5 qwen3.5-9b as a model input"
    os.environ["HF_HUB_OFFLINE"] = "1"
    print("VLM:", VLM_ID, flush=True)
    setup_vllm()
    import torch, vllm, transformers
    print(f"vllm {vllm.__version__} | transformers {transformers.__version__} | torch {torch.__version__} cuda {torch.version.cuda} | setup {time.time() - t0:.0f}s", flush=True)
    S = load_data()
    summary = {"gpus": gpus}
    llm, proc = load_vllm(1024 * 1024)
    ocr_1024 = run_ocr(llm, proc, S, 1024 * 1024, "1024")
    summary["ocr_1024"] = dict(cer_mean=float(ocr_1024.cer.mean()), cer_median=float(ocr_1024.cer.median()), cut=float(ocr_1024.cut.mean()))
    p_yes = run_answer_check(llm, proc, S, 1024 * 1024)
    S["p_yes"] = p_yes; summary["answer_check_acc"] = float(((p_yes > 0.5) == S.fac.values).mean())
    S["ocr"] = ocr_1024.ocr.values
    summary["diag_gold"] = run_diag(llm, proc, S, "transcription_steps", "gold")
    summary["diag_ocr"] = run_diag(llm, proc, S, "ocr", "ocr1024")
    S[["trace_id", "root_code", "fac", "p_yes", "question_id", "grade", "image_file"]].to_csv(f"{WORK}/sample_rows.csv", index=False)
    worst = ocr_1024.sort_values("cer", ascending=False).head(15)
    print("worst CER rows:", worst[["trace_id", "cer", "n_tok", "cut"]].to_string(), flush=True)
    json.dump(summary, open(f"{WORK}/summary.json", "w"), indent=1)
    # 768^2 OCR for a speed/accuracy comparison (new engine because max_pixels is fixed at engine start)
    del llm; import gc; gc.collect(); torch.cuda.empty_cache()
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel; destroy_model_parallel()
    except Exception:
        pass
    llm, proc = load_vllm(768 * 768)
    ocr_768 = run_ocr(llm, proc, S, 768 * 768, "768")
    summary["ocr_768"] = dict(cer_mean=float(ocr_768.cer.mean()), cer_median=float(ocr_768.cer.median()), cut=float(ocr_768.cut.mean()))
    json.dump(summary, open(f"{WORK}/summary.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summary, indent=1), f"| total {(time.time() - t0) / 60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
