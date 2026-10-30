# mis-diag-v1: Qwen3-4B-Instruct text diagnoser (gold transcriptions), classification head + QLoRA.
# task "train": 5-fold stratified (RARE pooled), 2 parallel fold workers (one per GPU), same-question in-context exemplars,
#               writes diag_oof_f{k}.csv (index=trace_id, 74 class probs) + diag_adapter_f{k} + classes.json + diag_report.json
# task "infer": attach fold adapters (+ reader transcriptions csv) -> per-fold probs, averaged -> diag_<split>_probs.csv
# v2: added _ensure_bnb() (same fix as diag-v1 v8) — Kaggle image ships bitsandbytes older than
#     the floor required by its transformers for bnb-4bit loading -> ImportError at model load.
import os, re, sys, json, glob, math, time, random, subprocess
import numpy as np, pandas as pd

def _ensure_bnb(min_ver=(0, 46, 1)):
    # Kaggle image ships bitsandbytes older than the floor required by its transformers
    # for bnb-4bit loading -> ImportError. Upgrade before any model load.
    try:
        import bitsandbytes as _b
        _ver = tuple(int(x) for x in str(getattr(_b, "__version__", "0.0.0")).split(".")[:3] if x.isdigit())
        if _ver >= min_ver:
            print("bnb ok:", _b.__version__, flush=True)
            return
    except Exception:
        pass
    print("installing bitsandbytes >=", ".".join(map(str, min_ver)), "...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "bitsandbytes>=" + ".".join(map(str, min_ver))], check=False)
    try:
        import bitsandbytes as _b
        print("bnb now:", _b.__version__, flush=True)
    except Exception as _e:
        print("bnb install failed:", _e, flush=True)

_ensure_bnb()

CONFIG = dict(
    task=os.environ.get("DIAG_TASK", "infer"),
    fold=os.environ.get("DIAG_FOLD", "-1"),
    epochs=3, lr=1e-4, r=32, alpha=64, ga=4, bs=4,
    max_len=1500, ex_chars=340, n_exemplars=2, label_smoothing=0.0,
    infer_split=os.environ.get("DIAG_SPLIT", "test"),
    infer_folds=[0, 1, 2, 3, 4],
    infer_prefix=os.environ.get("DIAG_PREFIX", "diag"),
)
WORK = "/kaggle/working"
SEED = 42

def find_data_dir():
    c = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True)
         if os.path.exists(os.path.join(os.path.dirname(p), "taxonomy_v1.csv"))]
    return os.path.dirname(c[0])

def find_model_dir(part="qwen3-4b", root="/kaggle/input"):
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        if part in cfg.lower():
            return os.path.dirname(cfg)
    for cfg in sorted(glob.glob(f"{root}/**/config.json", recursive=True)):
        try:
            if json.load(open(cfg)).get("model_type") == "qwen3":
                return os.path.dirname(cfg)
        except Exception:
            pass
    return None

def get_classes(train):
    path = f"{WORK}/classes.json"
    srcs = [path] + sorted(glob.glob("/kaggle/input/**/classes.json", recursive=True))
    for s in srcs:
        if os.path.exists(s):
            return json.load(open(s))
    cl = sorted(train["root_code"].unique())
    json.dump(cl, open(path, "w"))
    return cl

def make_folds(train, n_folds=5, seed=SEED):
    vc = train["root_code"].value_counts()
    strat = train["root_code"].where(train["root_code"].map(vc) >= n_folds, "RARE")
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(train), int)
    for k, (_, va) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(train, strat)):
        out[va] = k
    return out

PREAMBLE = ("You are diagnosing the ROOT misconception in an Indonesian K-12 student's handwritten maths working. "
            "Answer with exactly one root code from the taxonomy, or NONE if the working has no major misconception.\n")

def gold_final(t):
    for line in reversed([l for l in str(t).splitlines() if l.strip()]):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", line).strip()
        if s and not re.search(r"(student|correct|typo|annotator|illegible|unclear)", s, re.I):
            return s[:90]
    return "?"

def row_match(r):
    mv = getattr(r, "match_flag", None)
    if mv is None or str(mv) in ("", "nan", "None") or (isinstance(mv, float) and mv != mv):
        mv = getattr(r, "final_answer_correct", None)
    return str(mv) in ("1", "True", "YES", "true")

def build_prompt(r, exrow, ex_chars, n_ex):
    parts = [PREAMBLE,
             f"Grade {r.grade} | Topic: {r.topic_name}\n"
             f"Question: {str(r.question_text)[:900]}\n"
             f"Answer key: {r.correct_answer}\n"]
    if exrow is not None and n_ex:
        parts.append("Other students' workings on this same question:\n")
        for _, e in exrow.iterrows():
            t = str(e.transcription_steps)[:ex_chars].replace("\n", " / ")
            parts.append(f"[example | root={e.root_code}] {t}\n")
        parts.append("\n")
    t = str(r.transcription_steps)[:1500]
    parts.append("Student working to diagnose (transcribed):\n"
                 f"{t}\n"
                 f"Student final answer: {gold_final(t)}\n"
                 f"Final answer matches the key: {'YES' if row_match(r) else 'NO'}\n"
                 "The single root misconception code is:")
    return "".join(parts)

def attach_exemplars(df, ex_map, rng, n_ex):
    exs = []
    for r in df.itertuples():
        d = ex_map.get(r.question_id)
        if d is None:
            exs.append(None); continue
        cand = d[d.trace_id != r.trace_id] if "trace_id" in d.columns else d
        if len(cand) == 0:
            exs.append(None)
        else:
            exs.append(cand.iloc[rng.choice(len(cand), min(n_ex, len(cand)), replace=False)])
    df["exrow"] = exs
    return df

def train_fold(gpu_id, fold, train, classes, folds_arr, model_dir):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model
    c2i = {c: i for i, c in enumerate(classes)}
    tr = train.iloc[np.where(folds_arr != fold)[0]].copy()
    va = train.iloc[np.where(folds_arr == fold)[0]].copy()
    rng = np.random.RandomState(SEED + fold)
    ex_map = {q: d for q, d in tr.groupby("question_id")}
    tr = attach_exemplars(tr, ex_map, rng, CONFIG["n_exemplars"])
    va = attach_exemplars(va, ex_map, rng, CONFIG["n_exemplars"])
    prompts_tr = [build_prompt(r, r.exrow, CONFIG["ex_chars"], CONFIG["n_exemplars"]) for r in tr.itertuples()]
    y_tr = tr["root_code"].map(c2i).values
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=len(classes), quantization_config=bnb, dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa")
    model.config.pad_token_id = tok.pad_token_id
    lcfg = LoraConfig(r=CONFIG["r"], lora_alpha=CONFIG["alpha"], lora_dropout=0.05, bias="none",
                      task_type="SEQ_CLS",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      modules_to_save=["score"])
    model = get_peft_model(model, lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for n, p in model.named_parameters():
        if p.requires_grad: p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[f{fold}] trainable {sum(p.numel() for p in params) / 1e6:.1f}M | train {len(tr)} val {len(va)}", flush=True)
    opt = torch.optim.AdamW(params, lr=CONFIG["lr"], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 10)
    steps = math.ceil(len(prompts_tr) / (CONFIG["ga"] * CONFIG["bs"])) * CONFIG["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / steps))))
    t0 = time.time(); losses = []; step = 0; nans = 0
    for ep in range(CONFIG["epochs"]):
        order = np.random.RandomState(SEED + 100 + ep).permutation(len(prompts_tr))
        model.train()
        for bi in range(0, len(order), CONFIG["bs"]):
            idx = order[bi:bi + CONFIG["bs"]]
            enc = tok([prompts_tr[i] for i in idx], padding=True, truncation=True, max_length=CONFIG["max_len"], return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            yb = torch.tensor(y_tr[idx], dtype=torch.long, device=model.device)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), yb, label_smoothing=CONFIG["label_smoothing"]) / CONFIG["ga"]
            if not torch.isfinite(loss):
                nans += 1; opt.zero_grad(set_to_none=True); continue
            scaler.scale(loss).backward(); losses.append(loss.item() * CONFIG["ga"])
            if (bi // CONFIG["bs"] + 1) % CONFIG["ga"] == 0 or bi + CONFIG["bs"] >= len(order):
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if not math.isfinite(float(gn)): nans += 1; opt.zero_grad(set_to_none=True); continue
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if step % 20 == 0:
                    el = time.time() - t0; seen = step * CONFIG["ga"] * CONFIG["bs"]
                    print(f"[f{fold}] ep{ep} step {step}/{steps} loss {np.mean(losses[-40:]):.3f} nans {nans} | {el / seen:.2f} s/smp | ETA {el / step * (steps - step) / 60:.0f}m | peak {torch.cuda.max_memory_allocated() / 1e9:.1f}G", flush=True)
    outdir = f"{WORK}/diag_adapter_f{fold}"
    model.save_pretrained(outdir)
    model.eval(); probs = []
    va_prompts = [build_prompt(r, r.exrow, CONFIG["ex_chars"], CONFIG["n_exemplars"]) for r in va.itertuples()]
    with torch.no_grad():
        for bi in range(0, len(va_prompts), 16):
            enc = tok(va_prompts[bi:bi + 16], padding=True, truncation=True, max_length=CONFIG["max_len"], return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**enc).logits
            probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
    P = np.concatenate(probs)
    pd.DataFrame(P, index=va["trace_id"].astype(str).values).to_csv(f"{WORK}/diag_oof_f{fold}.csv")
    json.dump(dict(fold=fold, n_train=len(tr), n_val=len(va), minutes=round((time.time() - t0) / 60, 1), nans=nans),
              open(f"{WORK}/diag_f{fold}_state.json", "w"))
    print(f"[f{fold}] DONE {round((time.time() - t0) / 60)}min -> {outdir}", flush=True)
    del model; import gc; gc.collect(); torch.cuda.empty_cache()

def run_training(train, classes, folds_arr, model_dir):
    import torch
    import multiprocessing as mp
    n_gpu = max(1, torch.cuda.device_count())
    fold_list = list(range(5)) if CONFIG["fold"] == "-1" else [int(CONFIG["fold"])]
    todo = [f for f in fold_list if not os.path.exists(f"{WORK}/diag_oof_f{f}.csv")]
    print("folds todo:", todo, flush=True)
    ctx = mp.get_context("spawn")
    procs = {}
    for i, fold in enumerate(todo):
        p = ctx.Process(target=train_fold, args=(i % n_gpu, fold, train, classes, folds_arr, model_dir))
        p.start(); procs[fold] = p; print("spawned fold", fold, "on gpu", i % n_gpu, flush=True)
        time.sleep(60 if i % n_gpu == 0 else 0)
    for fold, p in procs.items():
        p.join(); print("fold", fold, "exit", p.exitcode, flush=True)

def _input_tree(max_dirs=600):
    out = []
    for root, dirs, files in os.walk("/kaggle/input"):
        if root[len("/kaggle/input"):].count(os.sep) <= 4:
            out.append(f"{root} :: dirs={','.join(sorted(dirs)[:12])} :: files={','.join(sorted(files)[:12])}")
        if len(out) >= max_dirs:
            out.append("...truncated"); break
    return "\n".join(out)

def _find_adapter_dirs():
    found = {}
    # 1) dataset zips -> materialize to WORK/adapters
    zips = sorted(set(glob.glob("/kaggle/input/**/diag_adapter_f*.zip", recursive=True)))
    for z in zips:
        m = re.search(r"(diag_adapter_f\d+)\.zip$", z)
        if not m: continue
        dest = f"{WORK}/adapters/{m.group(1)}"
        if not os.path.exists(os.path.join(dest, "adapter_config.json")):
            os.makedirs(dest, exist_ok=True)
            print("unzip", z, "->", dest, flush=True)
            subprocess.run(["unzip", "-o", z, "-d", dest], check=False)
        if os.path.exists(os.path.join(dest, "adapter_config.json")):
            found[m.group(1)] = dest
    # 2) plain dirs anywhere under /kaggle/input (bulletproof vs glob quirks)
    for root, dirs, files in os.walk("/kaggle/input"):
        for d in dirs:
            m = re.fullmatch(r"(diag_adapter_f\d+)", d)
            if m and "adapter_config.json" in files:
                found.setdefault(m.group(1), os.path.join(root, d))
    return found

def ensure_adapters(folds):
    os.makedirs(f"{WORK}/adapters", exist_ok=True)
    found = _find_adapter_dirs()
    missing = [f for f in folds if f not in found]
    if missing:
        print("MISSING adapters:", missing, flush=True)
        print(_input_tree(), flush=True)
        raise SystemExit(3)
    print("adapters found:", {k: found[k] for k in sorted(found)}, flush=True)
    return found

def find_adapter(fold):
    for c in [f"{WORK}/diag_adapter_f{fold}", f"{WORK}/adapters/diag_adapter_f{fold}"] + sorted(glob.glob(f"/kaggle/input/**/diag_adapter_f{fold}", recursive=True)):
        if os.path.exists(os.path.join(c, "adapter_config.json")):
            return c
    raise FileNotFoundError(f"diag_adapter_f{fold}")

def run_infer(train, classes, model_dir):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
    from peft import PeftModel
    split = CONFIG["infer_split"]
    DATA = find_data_dir()
    base = pd.read_csv(f"{DATA}/{split}.csv")
    rdr_path = next((p for p in [f"{WORK}/reader_{split}.csv"] + sorted(glob.glob("/kaggle/input/**/reader_*.csv", recursive=True))
                     if os.path.exists(p)), None)
    assert rdr_path, "reader transcription csv not found"
    rdr = pd.read_csv(rdr_path)
    print("reader:", rdr_path, len(rdr), flush=True)
    df = base.merge(rdr[["trace_id", "text", "match_flag"]], on="trace_id", how="inner")
    df["transcription_steps"] = df["text"]
    df["match_flag"] = df["match_flag"].fillna("")
    ex_map = {q: d for q, d in train.groupby("question_id")}
    df = attach_exemplars(df, ex_map, np.random.RandomState(SEED), CONFIG["n_exemplars"])
    prompts = [build_prompt(r, r.exrow, CONFIG["ex_chars"], CONFIG["n_exemplars"]) for r in df.itertuples()]
    folds = [f for f in CONFIG["infer_folds"] if f >= 0]
    if not folds:
        for f in range(5):
            try:
                find_adapter(f); folds.append(f)
            except FileNotFoundError:
                pass
    print("fold adapters:", folds, flush=True)
    ensure_adapters(folds)  # v3: fail-fast BEFORE model load; materializes dataset zips
    tok = AutoTokenizer.from_pretrained(model_dir); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    for fold in folds:
        fpath = f"{WORK}/{CONFIG['infer_prefix']}_{split}_f{fold}.csv"
        have = {}
        srcs = [fpath] + sorted(glob.glob(f"/kaggle/input/**/{CONFIG['infer_prefix']}_{split}_f{fold}.csv", recursive=True))
        for p in srcs:
            if os.path.exists(p):
                d = pd.read_csv(p, index_col=0); d.index = d.index.astype(str)
                for tid in d.index: have[tid] = d.loc[tid].values
        todo_idx = [i for i, t in enumerate(df.trace_id.astype(str)) if t not in have]
        print(f"[f{fold}] cached {len(have)} todo {len(todo_idx)}", flush=True)
        if todo_idx:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_dir, num_labels=len(classes), quantization_config=bnb, dtype=torch.float16,
                device_map={"": 0}, attn_implementation="sdpa")
            model.config.pad_token_id = tok.pad_token_id
            model = PeftModel.from_pretrained(model, find_adapter(fold))
            model.eval()
            t0 = time.time()
            with torch.no_grad():
                for bi in range(0, len(todo_idx), 24):
                    idx = todo_idx[bi:bi + 24]
                    enc = tok([prompts[i] for i in idx], padding=True, truncation=True, max_length=CONFIG["max_len"], return_tensors="pt")
                    enc = {k: v.to(model.device) for k, v in enc.items()}
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = model(**enc).logits
                    P = torch.softmax(logits.float(), -1).cpu().numpy()
                    for i, p in zip(idx, P):
                        have[str(df.trace_id.iloc[i])] = p
                    if (bi // 24) % 10 == 0:
                        el = time.time() - t0; dn = bi + 24
                        print(f"[f{fold}] {dn}/{len(todo_idx)} {el / dn:.2f} s/row ETA {el / dn * (len(todo_idx) - dn) / 60:.0f}m", flush=True)
            del model; import gc; gc.collect(); torch.cuda.empty_cache()
        pd.DataFrame([(k, *v) for k, v in have.items()], columns=["trace_id"] + [f"p{i}" for i in range(len(classes))]).set_index("trace_id").to_csv(fpath)
        print(f"[f{fold}] wrote {fpath} ({len(have)})", flush=True)
    # average folds
    mats = []
    for fj in folds:
        pp = f"{WORK}/{CONFIG['infer_prefix']}_{split}_f{fj}.csv"
        if os.path.exists(pp):
            d = pd.read_csv(pp, index_col=0); d.index = d.index.astype(str)
            mats.append(d)
    common = sorted(set.intersection(*[set(m.index) for m in mats]))
    A = np.mean([m.loc[common].values for m in mats], axis=0)
    cpath = f"{WORK}/{CONFIG['infer_prefix']}_{split}_probs.csv"
    pd.DataFrame(A, index=common, columns=[f"p{i}" for i in range(len(classes))]).to_csv(cpath)
    print("averaged ->", cpath, A.shape, flush=True)

def map3(y_true, top3):
    s = 0.0
    for t, preds in zip(y_true, top3):
        seen = []
        for k, p in enumerate(preds[:3]):
            if p in seen: continue
            seen.append(p)
            if p == t: s += 1.0 / (k + 1); break
    return s / len(y_true)

def main():
    DATA = find_data_dir()
    train = pd.read_csv(f"{DATA}/train.csv")
    classes = get_classes(train)
    model_dir = find_model_dir("qwen3-4b")
    print("model:", model_dir, "| classes:", len(classes), "| task:", CONFIG["task"], flush=True)
    if CONFIG["task"] == "train":
        folds_arr = make_folds(train)
        run_training(train, classes, folds_arr, model_dir)
        parts = [pd.read_csv(f, index_col=0) for f in sorted(glob.glob(f"{WORK}/diag_oof_f*.csv"))]
        if len(parts) == 5:
            O = pd.concat(parts)
            O = O.loc[~O.index.duplicated(keep="first")].loc[train.trace_id.astype(str)]
            cl = np.array(classes)
            top3 = [[cl[j] for j in np.argsort(-r)[:3]] for r in O.values]
            sc = map3(train["root_code"].values, top3)
            json.dump(dict(oof_map3=round(sc, 5), n=len(train), classes=len(classes)),
                      open(f"{WORK}/diag_report.json", "w"), indent=1)
            print("OOF MAP@3:", round(sc, 5), flush=True)
    else:
        run_infer(train, classes, model_dir)

if __name__ == "__main__":
    main()
