# Engine smoke test (GPU T4 x2, internet ON only for the vllm wheel): does Qwen3.8-27B-AWQ-INT4 (compressed-tensors W4A16, qwen3_5 arch)
# run under vLLM 0.31 fp16 TP=2 on two T4s, are its letter log-probs sane, how fast is prefill/decode, and how does it compare with the
# 9B on the SAME 150-row reasoning diagnosis (gold transcript, candidate list) and on reading 50 images?
# Outputs: profile.json, diag27_*.csv, ocr27.csv, summary27.json
import os, re, sys, glob, json, math, time, random, subprocess, importlib.util
import numpy as np, pandas as pd

SEED = 42
N_SAMPLE = 150
VLLM_VERSION = "vllm==0.31.0"
WORK = "/kaggle/working"
THINK_TOK = 1400
random.seed(SEED); np.random.seed(SEED)


def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)


def setup_vllm():
    global gpus
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
    print("GPUs:", gpus, flush=True)
    if importlib.util.find_spec("vllm") is None:
        whl = next((p for d in range(1, 7) for p in glob.glob("/kaggle/input/" + "*/" * d + "vllm-*.whl")), None)
        args = ["--no-index", "--find-links", os.path.dirname(whl), VLLM_VERSION] if whl else [VLLM_VERSION]
        print("installing vllm:", args[0], flush=True); pip(*args)
    for mod in ["torchaudio", "torchcodec"]:
        if importlib.util.find_spec(mod) is None:
            continue
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True)
        if r.returncode:
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", mod], check=True)


def find_model_dir(name_part):
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        if name_part in cfg.lower():
            return os.path.dirname(cfg)
    return None


def find_data_dir():
    c = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "taxonomy_v1.csv"))]
    return os.path.dirname(c[0])


def load_data():
    global DATA, train, TAX, CLASSES, C2I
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
    print("sample:", len(S), flush=True)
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


def boot(model_dir, with_images, eager, max_len, max_seqs):
    from vllm import LLM
    from transformers import AutoProcessor
    kw = dict(model=model_dir, dtype="half", tensor_parallel_size=2, seed=SEED, max_model_len=max_len, max_num_seqs=max_seqs,
              gpu_memory_utilization=0.90, enforce_eager=eager, mamba_ssm_cache_dtype="float32", max_logprobs=40,
              limit_mm_per_prompt={"image": 1 if with_images else 0, "video": 0}, disable_custom_all_reduce=True)
    if with_images:
        kw["mm_processor_kwargs"] = {"min_pixels": 256 * 32 * 32, "max_pixels": 768 * 768}
    if not eager:
        kw["max_cudagraph_capture_size"] = max_seqs
    t = time.time(); llm = LLM(**kw); print(f"engine up in {time.time() - t:.0f}s (eager={eager}, images={with_images})", flush=True)
    proc = AutoProcessor.from_pretrained(model_dir)
    return llm, proc


def chat(proc, content, think):
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=think)


def split_think(s):
    m = re.search(r"<think>(.*?)</think>(.*)", s, flags=re.S)
    if m:
        return m.group(1), m.group(2)
    return (s, "") if "<think>" in s else ("", s)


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
This student's working (line-by-line transcription):
{work}

Candidate root codes for this question (choose from these; NONE if the working is correct):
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


def build_diag(proc, r, fit, think):
    cands = candidates(r, fit)
    opts = "\n".join(f"{c}: {TAX[c][0]} - {TAX[c][1][:120]}" for c in cands)
    txt = DIAG.format(q=str(r.question_text)[:700], key=r.correct_answer, fewshot=fewshot(r, fit), work=str(r.transcription_steps)[:1500], options=opts)
    return chat(proc, [{"type": "text", "text": SYS + "\n\n" + txt}], think), cands


def parse_codes(ans):
    m = re.search(r"FINAL\s*:\s*(.+)", ans)
    line = m.group(1) if m else ans[-200:]
    out = []
    for c in re.findall(r"\b([A-Za-z]{2,4}-\d{2}|NONE)\b", line):
        c = "Dec-" + c[-2:] if c.upper() in ("DEC-01", "DEC-02") else c.upper()
        if c in TAX and c not in out: out.append(c)
    return out[:3]


LETTERS = "ABCDEFGHIJKLMNOPQRST"


def letter_ids(tok, letters):
    return [{t for t in (tok.convert_tokens_to_ids(L), tok.convert_tokens_to_ids("Ġ" + L)) if isinstance(t, int) and t != tok.unk_token_id} for L in letters]


def main():
    t0 = time.time()
    setup_vllm()
    import torch, vllm, transformers
    from vllm import SamplingParams
    print(f"vllm {vllm.__version__} | transformers {transformers.__version__} | torch {torch.__version__}", flush=True)
    M27 = find_model_dir("qwen3.8-27b-awq") or find_model_dir("27b-awq")
    assert M27, "attach the mis-fetch-qwen38-27b-awq kernel output"
    cfg = json.load(open(f"{M27}/config.json"))
    print("27B:", M27, "| model_type", cfg.get("model_type"), "| quant", json.dumps(cfg.get("quantization_config", {}))[:300], flush=True)
    S = load_data(); summary = {}
    # ---------------- boot ladder (text-only first)
    llm = proc = None
    for eager, max_len, max_seqs in [(True, 3072, 16), (False, 3072, 16), (True, 2560, 8)]:
        try:
            llm, proc = boot(M27, False, eager, max_len, max_seqs); summary["boot"] = dict(eager=eager, max_len=max_len, max_seqs=max_seqs); break
        except Exception as e:
            print("BOOT FAILED", eager, max_len, max_seqs, repr(e)[:800], flush=True)
            try:
                from vllm.distributed.parallel_state import destroy_model_parallel; destroy_model_parallel()
            except Exception:
                pass
            import gc; gc.collect(); torch.cuda.empty_cache()
    if llm is None:
        json.dump({"boot": "failed"}, open(f"{WORK}/summary27.json", "w")); print("ALL BOOTS FAILED"); return
    # ---------------- (1) letter log-prob sanity + prefill throughput on 100 no-think prompts
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, logprobs=40, seed=SEED)
    reqs, cand_list = [], []
    for r in S.head(100).itertuples():
        fit = train[train.trace_id != r.trace_id]
        p, cands = build_diag(proc, r, fit, False); reqs.append(p.replace("FINAL: CODE1, CODE2, CODE3", "the single letter of the best option")); cand_list.append(cands)
    # replace the option list with lettered options for the letter test
    reqs2 = []
    for r, cands in zip(S.head(100).itertuples(), cand_list):
        fit = train[train.trace_id != r.trace_id]
        opts = "\n".join(f"{LETTERS[i]}. {c}: {TAX[c][0]} - {TAX[c][1][:120]}" for i, c in enumerate(cands))
        txt = DIAG.format(q=str(r.question_text)[:700], key=r.correct_answer, fewshot=fewshot(r, fit), work=str(r.transcription_steps)[:1500], options=opts)
        txt = txt.replace("First solve the question yourself briefly, compare with the student's steps line by line, find the FIRST step whose idea or procedure is wrong and decide whether that error drives the final result. Then output exactly one line:\nFINAL: CODE1, CODE2, CODE3\nwith your best guess first and two alternatives (codes from the list above).",
                          "Answer with the single letter of the best option only.")
        reqs2.append(chat(proc, [{"type": "text", "text": SYS + "\n\n" + txt}], False))
    t1 = time.time(); outs = llm.generate(reqs2, sp1, use_tqdm=False); dt = time.time() - t1
    ptoks = sum(len(o.prompt_token_ids) for o in outs)
    ids = letter_ids(proc.tokenizer, LETTERS)
    score = 0.0; bad = 0
    for r, o, cands in zip(S.head(100).itertuples(), outs, cand_list):
        lp = o.outputs[0].logprobs[0]
        s = []
        for tids in ids[:len(cands)]:
            v = [lp[t].logprob for t in tids if t in lp]; s.append(np.logaddexp.reduce(v) if v else -np.inf)
        s = np.array(s)
        if not np.isfinite(s).any() or o.outputs[0].text.strip()[:1].upper() not in LETTERS[:len(cands)]: bad += 1
        s = np.where(np.isfinite(s), s, (s[np.isfinite(s)].min() - 2) if np.isfinite(s).any() else 0)
        order = [cands[j] for j in np.argsort(-s)][:3]
        if r.root_code in order: score += 1 / (order.index(r.root_code) + 1)
    summary["letter_test"] = dict(prefill_tok_s=ptoks / dt, prompt_tok_mean=ptoks / 100, non_letter_first=bad / 100, map3_nothink=score / 100)
    print(f"[LETTER 27B] prefill {ptoks / dt:.0f} tok/s | prompt tok mean {ptoks / 100:.0f} | non-letter/garbage {bad / 100:.2f} | MAP@3 (no-think letters, 100 rows) {score / 100:.4f}", flush=True)
    # ---------------- (2) BUDGET-FORCED reasoning diagnosis on all 150 rows: think up to B tokens, then force "</think>\n\nFINAL:" and decode the codes
    def budget_forced(llm, proc, rows, budget, tag):
        sp_a = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=budget, seed=SEED)
        sp_b = SamplingParams(temperature=0.0, max_tokens=28, seed=SEED)
        prompts = [build_diag(proc, r, train[train.trace_id != r.trace_id], True)[0] for r in rows.itertuples()]
        t1 = time.time(); outs = llm.generate(prompts, sp_a, use_tqdm=False)
        cont, idx = [], []
        finals = [None] * len(rows)
        for i, o in enumerate(outs):
            txt = o.outputs[0].text
            if "</think>" in txt and parse_codes(txt.split("</think>")[-1]):
                finals[i] = txt.split("</think>")[-1]
            else:
                body = txt.replace("</think>", "")
                cont.append(prompts[i] + body + "\n\nI have to decide now.\n</think>\n\nFINAL:"); idx.append(i)
        if cont:
            outs2 = llm.generate(cont, sp_b, use_tqdm=False)
            for i, o in zip(idx, outs2):
                finals[i] = "FINAL:" + o.outputs[0].text
        dt = time.time() - t1; ntok = sum(len(o.outputs[0].token_ids) for o in outs)
        recs, score, hit1 = [], 0.0, 0
        for r, f, o in zip(rows.itertuples(), finals, outs):
            codes = parse_codes(f or "")
            if r.root_code in codes: score += 1 / (codes.index(r.root_code) + 1)
            hit1 += bool(codes) and codes[0] == r.root_code
            recs.append(dict(trace_id=r.trace_id, true=r.root_code, pred=" ".join(codes), n_tok=len(o.outputs[0].token_ids), forced=f is not None and f.startswith("FINAL:"), fac=r.fac))
        d = pd.DataFrame(recs); d.to_csv(f"{WORK}/diag_{tag}.csv", index=False)
        wrong = d[~d.fac]
        w_score = np.mean([1 / (p.split().index(t) + 1) if t in p.split() else 0 for t, p in zip(wrong.true, wrong.pred)])
        res = dict(map3=score / len(rows), top1=hit1 / len(rows), map3_wrong=float(w_score), gen_tok_s=ntok / dt, s_per_row=dt / len(rows), forced_share=float(d.forced.mean()),
                   empty=float((d.pred == "").mean()))
        print(f"[{tag}] budget {budget} | {dt / len(rows):.2f} s/row | gen {ntok / dt:.0f} tok/s | forced {d.forced.mean():.2f} | empty {res['empty']:.2f} | "
              f"MAP@3 {res['map3']:.4f} | top1 {res['top1']:.3f} | MAP@3 wrong rows {w_score:.4f}", flush=True)
        return res
    summary["diag27_budget700"] = budget_forced(llm, proc, S, 700, "27b_budget700")
    json.dump(summary, open(f"{WORK}/summary27.json", "w"), indent=1)
    summary["diag27_budget1500"] = budget_forced(llm, proc, S, 1500, "27b_budget1500")
    json.dump(summary, open(f"{WORK}/summary27.json", "w"), indent=1)
    # ---------------- (3) image reading with the 27B (vision tower bf16->fp16): 50 images, CER vs gold
    try:
        from vllm.distributed.parallel_state import destroy_model_parallel; destroy_model_parallel()
    except Exception:
        pass
    del llm; import gc; gc.collect(); torch.cuda.empty_cache()
    try:
        llm, proc = boot(M27, True, summary["boot"]["eager"], 3072, 8)
        OCR_PROMPT = ("You are transcribing a photo of an Indonesian K-12 student's handwritten maths working.\nThe question was: {q}\n\n"
                      "Transcribe ONLY what the student wrote, verbatim, line by line, top to bottom, in this format:\nL1 | ...\nL2 | ...\n"
                      "Rules: keep the student's mistakes exactly as written (do NOT correct or solve anything); write maths in plain text or simple LaTeX; "
                      "mark crossed-out text as [crossed out: ...]; write [unclear] for illegible parts. Output only the transcription.")
        sp3 = SamplingParams(temperature=0.0, max_tokens=400, repetition_penalty=1.05, seed=SEED)
        rows = S.head(50)
        reqs = [{"prompt": chat(proc, [{"type": "image"}, {"type": "text", "text": OCR_PROMPT.format(q=str(r.question_text)[:600])}], False),
                 "multi_modal_data": {"image": load_image(f"{DATA}/images/train/{r.image_file}", 768 * 768)}} for r in rows.itertuples()]
        t1 = time.time(); outs = llm.generate(reqs, sp3, use_tqdm=False); dt = time.time() - t1
        import difflib
        def strip_notes(t):
            t = re.sub(r"\[[^\]]*\]", " ", str(t)); t = re.sub(r"^\s*L\d+\s*\|\s*", "", t, flags=re.M); return re.sub(r"\s+", " ", t).strip().lower()
        cers = [1 - difflib.SequenceMatcher(None, strip_notes(re.sub(r"<think>.*?</think>", "", o.outputs[0].text, flags=re.S)), strip_notes(r.transcription_steps)).ratio() for r, o in zip(rows.itertuples(), outs)]
        pd.DataFrame({"trace_id": rows.trace_id, "ocr": [o.outputs[0].text for o in outs], "cer": cers}).to_csv(f"{WORK}/ocr27.csv", index=False)
        summary["ocr"] = dict(s_per_img=dt / 50, cer_mean=float(np.mean(cers)), cer_median=float(np.median(cers)), nan_like=float(np.mean([len(o.outputs[0].text.strip()) < 5 for o in outs])))
        print(f"[OCR27] {dt / 50:.2f} s/img | CER mean {np.mean(cers):.3f} median {np.median(cers):.3f} | empty {summary['ocr']['nan_like']:.2f}", flush=True)
    except Exception as e:
        print("IMAGE ENGINE FAILED", repr(e)[:1000], flush=True); summary["ocr"] = "failed"
    json.dump(summary, open(f"{WORK}/summary27.json", "w"), indent=1)
    # ---------------- (4) same budget-forced diagnosis with the 9B for a direct comparison (if attached)
    try:
        shutdown_tmp = None
        try:
            from vllm.distributed.parallel_state import destroy_model_parallel; destroy_model_parallel()
        except Exception:
            pass
        del llm; gc.collect(); torch.cuda.empty_cache()
        M9 = None
        for cfg9 in glob.glob("/kaggle/input/**/config.json", recursive=True):
            try:
                if json.load(open(cfg9)).get("model_type") == "qwen3_5" and "27b" not in cfg9.lower():
                    M9 = os.path.dirname(cfg9); break
            except Exception:
                pass
        if M9:
            llm, proc = boot(M9, False, False, 4096, 24)
            summary["diag9_budget700"] = budget_forced(llm, proc, S, 700, "9b_budget700")
    except Exception as e:
        print("9B COMPARISON FAILED", repr(e)[:600], flush=True)
    json.dump(summary, open(f"{WORK}/summary27.json", "w"), indent=1)
    print("SUMMARY27", json.dumps(summary, indent=1), f"| total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
