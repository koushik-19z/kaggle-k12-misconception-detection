# Smoke test 2 (GPU T4 x2, internet ON for the vllm wheel): does REASONING fix the flat diagnoser, and can the final answer be
# extracted reliably?  Qwen3.5-9B via vLLM, same 150-row train sample as smoke 1 (seed 42), OCR texts reused from smoke 1's output.
#   D1  thinking ON, candidate list (prior top-12 + same-question codes + NONE), gold transcript     -> top-3 codes
#   D2  thinking ON, FULL taxonomy (76 codes), gold transcript                                        -> top-3 codes
#   D3  thinking ON, candidate list, smoke-1 OCR transcript                                           -> top-3 codes
#   A1  final-answer EXTRACTION from the image (no thinking) + symbolic match vs key                  -> accuracy vs final_answer_correct
#   A2  same but thinking ON (short)                                                                  -> accuracy
# Also logs decode throughput and thinking lengths. Outputs: diag2_*.csv, ans_*.csv, summary2.json
import os, re, sys, glob, json, math, time, random, subprocess, importlib.util
import numpy as np, pandas as pd

N_SAMPLE = 150
SEED = 42
VLLM_VERSION = "vllm==0.31.0"
WORK = "/kaggle/working"
THINK_TOK = 1400
random.seed(SEED); np.random.seed(SEED)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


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
    global gpus
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    print("GPUs:", gpus, flush=True)
    if importlib.util.find_spec("vllm") is None:
        whl = next((p for d in range(1, 7) for p in glob.glob("/kaggle/input/" + "*/" * d + "vllm-*.whl")), None)
        args = ["--no-index", "--find-links", os.path.dirname(whl), VLLM_VERSION] if whl else [VLLM_VERSION]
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
    TAX = {r.id: (r["name"], str(r.description)) for _, r in tax.iterrows()}
    TAX["NONE"] = ("No major misconception", "The method and the final answer are correct (only minor notation slips, if any).")
    train["fac"] = train.final_answer_correct.astype(str).str.lower().isin(["true", "1"])
    CLASSES = sorted(train.root_code.unique()); C2I = {c: i for i, c in enumerate(CLASSES)}
    rng = np.random.RandomState(SEED)
    none_idx = rng.choice(train.index[train.root_code == "NONE"], 50, replace=False)
    err_idx = rng.choice(train.index[train.root_code != "NONE"], N_SAMPLE - 50, replace=False)
    S = train.loc[np.concatenate([none_idx, err_idx])].copy().reset_index(drop=True)
    # OCR text from smoke 1 (attached kernel output)
    ocr_files = glob.glob("/kaggle/input/**/ocr_1024.csv", recursive=True)
    if ocr_files:
        o = pd.read_csv(ocr_files[0]); S = S.merge(o[["trace_id", "ocr"]], on="trace_id", how="left")
        print("OCR rows merged:", S.ocr.notna().sum(), flush=True)
    else:
        S["ocr"] = ""
        print("WARNING: smoke-1 OCR output not found; D3 will be skipped", flush=True)
    print("sample:", len(S), "| NONE", (S.root_code == "NONE").sum(), flush=True)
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


def load_vllm(max_pixels):
    from vllm import LLM
    from transformers import AutoProcessor
    llm = LLM(model=VLM_ID, dtype="half", tensor_parallel_size=len(gpus), seed=SEED, max_model_len=6144, max_num_seqs=32,
              gpu_memory_utilization=0.90, enforce_eager=False, limit_mm_per_prompt={"image": 1, "video": 0},
              mm_processor_kwargs={"min_pixels": 256 * 32 * 32, "max_pixels": max_pixels}, mamba_ssm_cache_dtype="float32")
    proc = AutoProcessor.from_pretrained(VLM_ID)
    ip = proc.image_processor
    ip.size = {"shortest_edge": 256 * 32 * 32, "longest_edge": max_pixels}
    return llm, proc


def chat(proc, content, think):
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=think)


def split_think(s):
    m = re.search(r"<think>(.*?)</think>(.*)", s, flags=re.S)
    if m:
        return m.group(1), m.group(2)
    if "<think>" in s and "</think>" not in s:
        return s, ""  # thinking never finished
    return "", s


# ----------------------------------------------------------------------------- answer normalisation (symbolic match)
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
    s = s.replace(",", ".")
    s = s.rstrip(".")
    return s


def to_num(s):
    try:
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return float(s)
        m = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?", s)
        if m:
            return float(m.group(1)) / float(m.group(2))
        m = re.fullmatch(r"(-?\d+)\s*(\d+)/(\d+)", s)
        if m:
            return float(m.group(1)) + float(m.group(2)) / float(m.group(3))
    except Exception:
        return None
    return None


def sym_match(student, key):
    a, b = norm_ans(student), norm_ans(key)
    if not a or a in {"?", "none", "tidakada"}:
        return 0
    if a == b or a.endswith("=" + b):
        return 1
    na, nb = to_num(a.split("=")[-1]), to_num(b)
    if na is not None and nb is not None and abs(na - nb) < 1e-6 * max(1, abs(nb)):
        return 1
    return 0


# ----------------------------------------------------------------------------- prior + candidates
def question_prior(df_fit, a_q=8.0, a_t=16.0):
    K = len(CLASSES)
    g = np.bincount(df_fit.root_code.map(C2I), minlength=K) + 0.5; g = g / g.sum()
    topic = {t: (np.bincount(d.root_code.map(C2I), minlength=K) + a_t * g) / (len(d) + a_t) for t, d in df_fit.groupby("topic_name")}
    ques = {}
    for q, d in df_fit.groupby("question_id"):
        pt = topic.get(d.topic_name.iloc[0], g)
        ques[q] = (np.bincount(d.root_code.map(C2I), minlength=K) + a_q * pt) / (len(d) + a_q)
    return g, topic, ques


def candidates(r, fit, k=12):
    g, topic, ques = question_prior(fit)
    pq = ques.get(r.question_id, topic.get(r.topic_name, g))
    cands = [CLASSES[j] for j in np.argsort(-pq)[:k] if CLASSES[j] != "NONE"]
    for c in fit[fit.question_id == r.question_id].root_code:
        if c not in cands and c != "NONE": cands.append(c)
    return cands + ["NONE"]


SYS = ("You are an experienced Indonesian K-12 mathematics teacher. You diagnose the ROOT misconception in a student's handwritten working: "
       "the wrong idea or wrong procedure that the rest of the working follows from (not necessarily the first slip written). "
       "Minor notation issues that do not change the result are NOT a root. If the method and final answer are correct, the root is NONE.")

DIAG = """Question: {q}
Answer key: {key}
{fewshot}
This student's working (line-by-line transcription{note}):
{work}

{optlabel}
{options}

First solve the question yourself briefly, compare with the student's steps line by line, find the FIRST step whose idea or procedure is wrong and decide whether that error drives the final result. Then output exactly one line:
FINAL: CODE1, CODE2, CODE3
with your best guess first and two alternatives (codes from the list above)."""


def fewshot(r, fit, n=4):
    same = fit[fit.question_id == r.question_id].head(n)
    if not len(same):
        return ""
    fs = "\nOther students' workings on the SAME question, with the expert's root diagnosis:\n"
    for e in same.itertuples():
        expl = ""
        try:
            f = json.loads(e.misconceptions); root = [x for x in f if x.get("root")]
            if root: expl = " - " + str(root[0].get("text", ""))[:160]
        except Exception:
            pass
        fs += f"[example] root = {e.root_code}{expl}\n{str(e.transcription_steps)[:450]}\n"
    return fs


def build_diag(proc, r, work, note, fit, full_tax, think):
    if full_tax:
        opts = "\n".join(f"{c}: {TAX[c][0]} - {TAX[c][1][:90]}" for c in CLASSES if c != "NONE") + "\nNONE: " + TAX["NONE"][0]
        label = "All possible root codes:"
    else:
        cands = candidates(r, fit)
        opts = "\n".join(f"{c}: {TAX[c][0]} - {TAX[c][1][:120]}" for c in cands)
        label = "Candidate root codes for this question (choose from these; NONE if the working is correct):"
    txt = DIAG.format(q=str(r.question_text)[:700], key=r.correct_answer, fewshot=fewshot(r, fit), note=note, work=str(work)[:1500], optlabel=label, options=opts)
    return chat(proc, [{"type": "text", "text": SYS + "\n\n" + txt}], think)


def parse_codes(ans):
    m = re.search(r"FINAL\s*:\s*(.+)", ans)
    line = m.group(1) if m else ans[-200:]
    found = re.findall(r"\b([A-Za-z]{2,4}-\d{2}|NONE)\b", line)
    out = []
    for c in found:
        c = c.upper() if c.upper() != "DEC-01" and c.upper() != "DEC-02" else c
        # taxonomy uses 'Dec-01'/'Dec-02' capitalisation
        if c.upper() in ("DEC-01", "DEC-02"):
            c = "Dec-" + c[-2:]
        if c in TAX and c not in out:
            out.append(c)
    return out[:3]


def run_diag(llm, proc, S, work_col, note, full_tax, tag, think=True):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.6 if think else 0.0, top_p=0.95, top_k=20, max_tokens=THINK_TOK if think else 64, seed=SEED)
    reqs = []
    for r in S.itertuples():
        fit = train[train.trace_id != r.trace_id]
        reqs.append(build_diag(proc, r, getattr(r, work_col), note, fit, full_tax, think))
    t1 = time.time(); outs = llm.generate(reqs, sp, use_tqdm=False); dt = time.time() - t1
    recs, score, hit1, ntok = [], 0.0, 0, 0
    for r, o in zip(S.itertuples(), outs):
        txt = o.outputs[0].text; think_txt, ans = split_think(txt)
        codes = parse_codes(ans if ans else txt)
        if r.root_code in codes: score += 1.0 / (codes.index(r.root_code) + 1)
        hit1 += bool(codes) and codes[0] == r.root_code
        ntok += len(o.outputs[0].token_ids)
        recs.append(dict(trace_id=r.trace_id, true=r.root_code, pred=" ".join(codes), n_tok=len(o.outputs[0].token_ids), cut=o.outputs[0].finish_reason == "length",
                         think_chars=len(think_txt), prompt_tok=len(o.prompt_token_ids), fac=r.fac))
    d = pd.DataFrame(recs); d.to_csv(f"{WORK}/diag2_{tag}.csv", index=False)
    wrong = d[~d.fac]
    w_score = np.mean([1.0 / (p.split().index(t) + 1) if t in p.split() else 0.0 for t, p in zip(wrong.true, wrong.pred)]) if len(wrong) else 0
    print(f"[DIAG2 {tag}] {dt:.0f}s = {dt / len(S):.2f} s/row | gen tok/s {ntok / dt:.0f} | mean gen tok {ntok / len(S):.0f} | cut {d.cut.mean():.2f} | "
          f"empty-pred {(d.pred == '').mean():.2f} | MAP@3 {score / len(S):.4f} | top1 {hit1 / len(S):.3f} | MAP@3 on wrong-answer rows {w_score:.4f}", flush=True)
    return score / len(S)


ANS_EXTRACT = """Look at the photo of the student's handwritten maths working.
Question: {q}
Answer key (do NOT use it to guess; only report what the student wrote): {key}

What is the student's FINAL answer as written on the page (the last result they give, usually boxed/underlined or after 'Jadi'/'Jawab')?
Output exactly one line:
FINAL: <the student's final answer, verbatim, or ? if there is no final answer>"""


def run_extract(llm, proc, S, think, tag):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0 if not think else 0.6, top_p=0.95, max_tokens=600 if think else 48, seed=SEED)
    reqs = []
    for r in S.itertuples():
        im = load_image(f"{DATA}/images/train/{r.image_file}", 768 * 768)
        reqs.append({"prompt": chat(proc, [{"type": "image"}, {"type": "text", "text": ANS_EXTRACT.format(q=str(r.question_text)[:600], key=r.correct_answer)}], think),
                     "multi_modal_data": {"image": im}})
    t1 = time.time(); outs = llm.generate(reqs, sp, use_tqdm=False); dt = time.time() - t1
    recs = []
    for r, o in zip(S.itertuples(), outs):
        _, ans = split_think(o.outputs[0].text)
        m = re.search(r"FINAL\s*:\s*(.+)", ans or o.outputs[0].text)
        fa = m.group(1).strip() if m else ""
        recs.append(dict(trace_id=r.trace_id, final=fa, key=r.correct_answer, fac=r.fac, match=sym_match(fa, r.correct_answer)))
    d = pd.DataFrame(recs); d.to_csv(f"{WORK}/ans_{tag}.csv", index=False)
    acc = (d.match.astype(bool) == d.fac.astype(bool)).mean()
    print(f"[EXTRACT {tag}] {dt / len(S):.2f} s/img | symbolic-match accuracy vs final_answer_correct {acc:.3f} | "
          f"recall(correct) {d[d.fac].match.mean():.3f} | specificity(wrong) {1 - d[~d.fac].match.mean():.3f} | empty {(d.final == '').mean():.2f}", flush=True)
    return acc


def main():
    global VLM_ID
    t0 = time.time()
    VLM_ID = find_local_model("qwen3_5"); assert VLM_ID
    os.environ["HF_HUB_OFFLINE"] = "1"
    setup_vllm()
    import torch, vllm, transformers
    print(f"vllm {vllm.__version__} | transformers {transformers.__version__} | torch {torch.__version__} | setup {time.time() - t0:.0f}s", flush=True)
    S = load_data()
    # symbolic matcher sanity on GOLD last line
    gold_last = [str(t).strip().splitlines()[-1] if str(t).strip() else "" for t in S.transcription_steps]
    gm = np.array([sym_match(re.sub(r"^\s*L\d+\s*\|\s*", "", g), k) for g, k in zip(gold_last, S.correct_answer)])
    print(f"[SYMBOLIC on gold last line] agreement with final_answer_correct {(gm.astype(bool) == S.fac.values).mean():.3f}", flush=True)
    summary = {}
    llm, proc = load_vllm(768 * 768)
    summary["extract_nothink"] = run_extract(llm, proc, S, False, "nothink")
    summary["extract_think"] = run_extract(llm, proc, S, True, "think")
    summary["D0_gold_cands_nothink"] = run_diag(llm, proc, S, "transcription_steps", "", False, "gold_cands_nothink", think=False)
    summary["D1_gold_cands_think"] = run_diag(llm, proc, S, "transcription_steps", "", False, "gold_cands_think")
    summary["D2_gold_fulltax_think"] = run_diag(llm, proc, S, "transcription_steps", "", True, "gold_fulltax_think")
    if S.ocr.notna().any():
        summary["D3_ocr_cands_think"] = run_diag(llm, proc, S, "ocr", ", produced by OCR, may contain reading errors", False, "ocr_cands_think")
    json.dump(summary, open(f"{WORK}/summary2.json", "w"), indent=1)
    print("SUMMARY2", json.dumps(summary, indent=1), f"| total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
