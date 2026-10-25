# BUNDLE: common, answers, prompts, vllm_utils
# Production diagnoser runner (GPU T4 x2). One engine, one mode, train-OOF and/or test, chunk-cached and resumable.
# Edit CONFIG, then `python tools/build_kernel.py kernels/diag_runner` and push. All derived artefacts (folds, priors, candidates,
# exemplars) are recomputed in-notebook from train.csv with the same seeds as src/prepare.py, so nothing but code is uploaded.
import os, re, sys, json, time, glob, random
import numpy as np, pandas as pd

CONFIG = dict(
    model_hint="qwen3.8-27b-awq",     # substring of the attached model folder; falls back to model_type qwen3_5 (the 9B)
    mode="reason",                    # "reason": think + 'FINAL: c1, c2, c3'   |  "letter": single-letter log-probs, no thinking
    think=True,
    splits=["train", "test"],         # train = 5-fold OOF rows with fold-aware exemplars/candidates
    work_source="gold",               # "gold" (train only) | "reader": reads reader_<split>.csv (trace_id, text, final, p_match) from inputs
    with_image=False,                 # append the student photo (image member)
    max_pixels=768 * 768,
    k_prior=12, n_exemplars=4,
    max_tokens=1400, temperature=0.6, max_len=4096, max_seqs=24, chunk=48,
    tag="d27_reason",
    seed=42,
)
WORK = "/kaggle/working"
random.seed(CONFIG["seed"]); np.random.seed(CONFIG["seed"])


def load_reader(split):
    if split == "train":
        parts = sorted(glob.glob("/kaggle/input/**/reader_oof_rf*.csv", recursive=True)) + glob.glob("/kaggle/input/**/reader_oof_all.csv", recursive=True)
        if parts:
            d = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("trace_id"); print("reader OOF files:", len(parts), "rows", len(d), flush=True); return d
    for p in glob.glob(f"/kaggle/input/**/reader_{split}.csv", recursive=True):
        d = pd.read_csv(p); print("reader file:", p, len(d), flush=True); return d
    raise FileNotFoundError(f"reader transcripts for {split} not attached")


def main():
    t0 = time.time()
    ensure_vllm()
    import torch, vllm
    from vllm import SamplingParams
    print("vllm", vllm.__version__, "| gpus", gpu_info(), flush=True)
    model_dir = find_model_dir(name_part=CONFIG["model_hint"]) or find_model_dir(model_type="qwen3_5")
    print("MODEL:", model_dir, flush=True)
    DATA = find_data_dir()
    train = pd.read_csv(f"{DATA}/train.csv"); test = pd.read_csv(f"{DATA}/test.csv"); tax = pd.read_csv(f"{DATA}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); set_taxonomy(tax, classes)
    folds = make_folds(train, 5, 42)
    fold = np.zeros(len(train), int)
    for k, (_, va) in enumerate(folds):
        fold[va] = k
    train["fold"] = fold
    train["fac"] = train.final_answer_correct.astype(str).str.lower().isin(["true", "1"])
    llm, proc, eng = boot_engine(model_dir, CONFIG["with_image"], CONFIG["max_len"], CONFIG["max_seqs"], CONFIG["max_pixels"], seed=CONFIG["seed"])
    json.dump(dict(model=model_dir, engine=eng, config=CONFIG), open(f"{WORK}/run_config_{CONFIG['tag']}.json", "w"), indent=1)
    letter_mode = CONFIG["mode"] == "letter"
    if letter_mode:
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=40, seed=CONFIG["seed"])
    else:
        sp = SamplingParams(temperature=CONFIG["temperature"] if CONFIG["think"] else 0.0, top_p=0.95, top_k=20,
                            max_tokens=CONFIG["max_tokens"] if CONFIG["think"] else 96, seed=CONFIG["seed"])

    for split in CONFIG["splits"]:
        df = train if split == "train" else test
        reader = load_reader(split) if CONFIG["work_source"] == "reader" else None
        if reader is not None:
            df = df.merge(reader.rename(columns={"text": "reader_text"}), on="trace_id", how="left")
        # priors + candidate/exemplar sources
        if split == "train":
            pr_rows = np.zeros((len(df), len(classes)), np.float32)
            for k, (trn, va) in enumerate(folds):
                p = Priors(classes, 8, 16).fit(train.iloc[trn]); pr_rows[va] = p.predict(train.iloc[va])[0]
        else:
            pr_rows = Priors(classes, 8, 16).fit(train).predict(df)[0]
        reqs, meta = [], {}
        for i, r in enumerate(df.itertuples()):
            fit = train[train.fold != r.fold] if split == "train" else train
            same = fit[fit.question_id == r.question_id]
            cands = candidate_list(pr_rows[i], list(same.root_code), CONFIG["k_prior"])
            ex, per = [], {}
            for e in same.itertuples():
                if per.get(e.root_code, 0) < 2 and len(ex) < CONFIG["n_exemplars"]:
                    ex.append(e.Index); per[e.root_code] = per.get(e.root_code, 0) + 1
            ex_rows = train.loc[ex]
            if reader is not None:
                work = str(getattr(r, "reader_text", "")); note = ", produced by OCR and may contain reading errors"
                fin = str(getattr(r, "final", "")); pm = float(getattr(r, "p_match", 0.5) or 0.5)
                lvl = answers_match(fin, r.correct_answer)
                answer_line = f"Student's final answer as read: {fin or '?'} ; symbolic match with key: {['no', 'same value, different form', 'yes'][lvl]} ; reader's match confidence {pm:.2f}\n"
            else:
                work = str(r.transcription_steps); note = ""
                lvl = answers_match(re.sub(r'^\s*L\d+\s*\|\s*', '', str(r.transcription_steps).strip().splitlines()[-1]) if str(r.transcription_steps).strip() else "", r.correct_answer)
                answer_line = f"Symbolic check of the last line against the key: {['no match', 'same value, different form', 'match'][lvl]}\n"
            txt = build_prompt_text(r, work, note, ex_rows, cands, "letter" if letter_mode else "reason", answer_line)
            content = ([{"type": "image"}] if CONFIG["with_image"] else []) + [{"type": "text", "text": txt}]
            prompt = chat(proc, content, CONFIG["think"] and not letter_mode)
            req = {"prompt": prompt, "multi_modal_data": {"image": load_image(f"{DATA}/images/{split}/{r.image_file}", CONFIG["max_pixels"])}} if CONFIG["with_image"] else prompt
            key = f"{CONFIG['tag']}|{len(cands)}|{len(ex)}|{'img' if CONFIG['with_image'] else 'txt'}"
            reqs.append((r.trace_id, key, req)); meta[r.trace_id] = cands
        cache = ChunkCache(f"{WORK}/{CONFIG['tag']}_{split}.csv")
        ids_cache = {}

        def make_record(trace_id, o):
            cands = meta[trace_id]
            if letter_mode:
                n = len(cands)
                if n not in ids_cache: ids_cache[n] = letter_token_ids(proc.tokenizer, n)
                p = option_probs(o.outputs[0].logprobs[0], ids_cache[n])
                order = [cands[j] for j in np.argsort(-p)]
                return dict(pred=" ".join(order[:3]), cands=" ".join(cands), probs=" ".join(f"{x:.5f}" for x in p), first=o.outputs[0].text.strip()[:4],
                            n_tok=1, cut=False, prompt_tok=len(o.prompt_token_ids))
            th, ans = split_think(o.outputs[0].text); codes = parse_codes(ans if ans else o.outputs[0].text)
            return dict(pred=" ".join(codes), cands=" ".join(cands), n_tok=len(o.outputs[0].token_ids), cut=o.outputs[0].finish_reason == "length",
                        think_chars=len(th), prompt_tok=len(o.prompt_token_ids))

        res = generate_chunked(llm, reqs, sp, cache, make_record, chunk=CONFIG["chunk"], label=f"{CONFIG['tag']}-{split}")
        # 76-column matrix for stacking
        res = res.set_index("trace_id").loc[df.trace_id].reset_index()
        M = np.zeros((len(df), len(classes)), np.float32)
        for i, rec in enumerate(res.itertuples()):
            if letter_mode:
                for c, p in zip(str(rec.cands).split(), [float(x) for x in str(rec.probs).split()]):
                    M[i, classes.index(c)] = p
            else:
                M[i] = codes_to_row(str(rec.pred).split())
        np.save(f"{WORK}/{CONFIG['tag']}_{split}.npy", M)
        if split == "train":
            y = df.root_code.values; preds = [str(p).split() for p in res.pred]
            sc = map3(y, preds); top1 = np.mean([p[0] == t if p else False for p, t in zip(preds, y)])
            wrong = ~df.fac.values
            scw = map3(y[wrong], [p for p, w in zip(preds, wrong) if w])
            in_c = np.mean([t in str(c).split() for t, c in zip(y, res.cands)])
            print(f"[OOF {CONFIG['tag']}] MAP@3 {sc:.4f} | top1 {top1:.3f} | MAP@3 wrong-answer rows {scw:.4f} | cand recall {in_c:.3f} | "
                  f"cut {res.cut.mean():.2f} | prompt tok mean {res.prompt_tok.mean():.0f}", flush=True)
            json.dump(dict(map3=sc, top1=float(top1), map3_wrong=scw, cand_recall=float(in_c)), open(f"{WORK}/{CONFIG['tag']}_oof_report.json", "w"))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
