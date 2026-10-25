# BUNDLE: common, answers
# Time-boxed, resumable text classifier (GPU, <= ~10 min per run): multilingual-e5-base encoder + 76-way head on
#   "question | key | transcript | answer-check" text. Jobs: f0/f1/f2 = rfold OOF models (train on the other two thirds, predict the held-out
#   third on MACHINE transcripts), full = all rows -> test. Machine transcripts: reader_oof_rf*.csv where available, else the public
#   zero-shot OCR (attached public kernel). Test text: reader_test.csv (private cache dataset) where available, else public OCR.
#   Checkpoints per epoch under /kaggle/working/textclf_e5_<job>/ and resumed from any attached copy (cache dataset).
import os, re, sys, json, math, time, glob, random, subprocess
import numpy as np, pandas as pd

CONFIG = dict(
    jobs=["f0", "f1", "f2", "full"], epochs=4, lr=3e-5, head_lr=1e-3, bs=16, max_len=512, label_smoothing=0.1,
    model_id="intfloat/multilingual-e5-base", time_budget_min=10.0, seed=42,
)
WORK = "/kaggle/working"
T0 = time.time()


def find_data_dir():
    c = [p for p in glob.glob("/kaggle/input/**/train.csv", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "taxonomy_v1.csv"))]
    return os.path.dirname(c[0])


def rfold_split(train):
    from sklearn.model_selection import StratifiedKFold
    vc = train.root_code.value_counts(); strat = train.root_code.where(train.root_code.map(vc) >= 3, "RARE")
    rf = np.zeros(len(train), int)
    for k, (_, va) in enumerate(StratifiedKFold(3, shuffle=True, random_state=7).split(train, strat)):
        rf[va] = k
    return rf


def last_line(t):
    for l in reversed([l for l in str(t).splitlines() if l.strip()]):
        s = re.sub(r"^\s*L\d+\s*\|\s*", "", l).strip(); s2 = re.sub(r"\[.*?\]", "", s).strip()
        if s2 and not is_comment_line(s2):
            return s2
    return ""


def clean(t):
    t = re.sub(r"^\s*L\d+\s*\|\s*", "", str(t), flags=re.M); t = re.sub(r"^(FINAL|MATCH)\s*\|.*$", "", t, flags=re.M)
    return re.sub(r"\s+", " ", t).strip()


def build_text(r, work, machine, final=None):
    lvl = answers_match(final if final else last_line(work), r.correct_answer)
    mt = ["no match", "same value different form", "match"][lvl]
    return (f"query: kelas {r.grade} | {r.topic_name} | soal: {str(r.question_text)[:400]} | kunci: {r.correct_answer} | jawaban akhir vs kunci: {mt}"
            f" | pekerjaan siswa{' (OCR)' if machine else ''}: {clean(work)[:1100]}")


def load_sources(DATA, train, test):
    pub_tr = pub_te = None
    for p in glob.glob("/kaggle/input/**/ocr_train_qwen3.5-9b.csv", recursive=True):
        pub_tr = pd.read_csv(p).set_index("trace_id")["ocr"].fillna("")
    for p in glob.glob("/kaggle/input/**/ocr_test_qwen3.5-9b.csv", recursive=True):
        pub_te = pd.read_csv(p).set_index("trace_id")["ocr"].fillna("")
    parts = sorted(glob.glob("/kaggle/input/**/reader_oof_rf*.csv", recursive=True))
    rd_oof = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates("trace_id").set_index("trace_id") if parts else None
    rt = [p for p in glob.glob("/kaggle/input/**/reader_test.csv", recursive=True)]
    rd_te = pd.read_csv(rt[0]).drop_duplicates("trace_id").set_index("trace_id") if rt else None
    print(f"sources: public OCR train {pub_tr is not None} test {pub_te is not None} | reader OOF rows {0 if rd_oof is None else len(rd_oof)} | reader test rows {0 if rd_te is None else len(rd_te)}", flush=True)
    return pub_tr, pub_te, rd_oof, rd_te


def main():
    import torch, torch.nn as nn
    from transformers import AutoTokenizer, AutoModel
    torch.manual_seed(CONFIG["seed"]); rng = np.random.RandomState(CONFIG["seed"])
    DATA = find_data_dir(); train = pd.read_csv(f"{DATA}/train.csv"); test = pd.read_csv(f"{DATA}/test.csv"); tax = pd.read_csv(f"{DATA}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); K = len(classes); c2i = {c: i for i, c in enumerate(classes)}
    train["rfold"] = rfold_split(train); y_all = train.root_code.map(c2i).values
    pub_tr, pub_te, rd_oof, rd_te = load_sources(DATA, train, test)

    def machine_text(r):
        if rd_oof is not None and r.trace_id in rd_oof.index:
            x = rd_oof.loc[r.trace_id]; return build_text(r, x["text"], True, str(x.get("final", "")) or None)
        if pub_tr is not None and r.trace_id in pub_tr.index:
            return build_text(r, pub_tr[r.trace_id], True)
        return None

    gold_text = {r.trace_id: build_text(r, r.transcription_steps, False) for r in train.itertuples()}
    mach_text = {r.trace_id: machine_text(r) for r in train.itertuples()}
    test_text = []
    for r in test.itertuples():
        if rd_te is not None and r.trace_id in rd_te.index:
            x = rd_te.loc[r.trace_id]; test_text.append(build_text(r, x["text"], True, str(x.get("final", "")) or None))
        else:
            test_text.append(build_text(r, pub_te[r.trace_id] if pub_te is not None and r.trace_id in pub_te.index else "", True))
    tok = AutoTokenizer.from_pretrained(CONFIG["model_id"])

    class Clf(nn.Module):
        def __init__(self):
            super().__init__(); self.enc = AutoModel.from_pretrained(CONFIG["model_id"]); h = self.enc.config.hidden_size
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, K))
        def forward(self, **enc):
            o = self.enc(**enc).last_hidden_state; m = enc["attention_mask"].unsqueeze(-1).float()
            return self.head((o * m).sum(1) / m.sum(1))

    def run_job(job):
        state_path = f"{WORK}/textclf_e5_{job}_state.json"; model_path = f"{WORK}/textclf_e5_{job}_model.pt"
        # resume from an attached copy (cache dataset / previous output) if present
        prev = [p for p in glob.glob(f"/kaggle/input/**/textclf_e5_{job}_state.json", recursive=True)]
        state = {"epoch": 0}
        if prev:
            state = json.load(open(prev[0])); print(f"[{job}] found checkpoint at epoch {state['epoch']} done={state.get('done')}", flush=True)
        if state.get("done"):
            json.dump(state, open(state_path, "w")); print(f"[{job}] already done", flush=True); return True
        prev_model = [p for p in glob.glob(f"/kaggle/input/**/textclf_e5_{job}_model.pt", recursive=True)]
        if job == "full":
            tr_ids = list(train.trace_id); ho = train.iloc[:0]
        else:
            k = int(job[-1]); tr_ids = list(train.trace_id[train.rfold != k]); ho = train[train.rfold == k]
        rows = [(gold_text[t], y_all[i]) for i, t in enumerate(train.trace_id) if t in set(tr_ids)]
        rows += [(mach_text[t], y_all[i]) for i, t in enumerate(train.trace_id) if t in set(tr_ids) and mach_text[t]]
        model = Clf().to(0)
        if prev and prev_model and state["epoch"] > 0:
            model.load_state_dict(torch.load(prev_model[0], map_location="cuda:0"))
        counts = np.bincount([y for _, y in rows], minlength=K) + 1.0
        if not (prev and prev_model and state["epoch"] > 0):
            with torch.no_grad(): model.head[1].bias.copy_(torch.log(torch.tensor(counts / counts.sum())).float())
        opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": CONFIG["lr"]}, {"params": model.head.parameters(), "lr": CONFIG["head_lr"]}], weight_decay=0.01)
        steps_per_epoch = math.ceil(len(rows) / CONFIG["bs"]); total = steps_per_epoch * CONFIG["epochs"]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.05, 0.5 * (1 + math.cos(math.pi * s / total))))
        for _ in range(state["epoch"] * steps_per_epoch): sched.step()
        scaler = torch.amp.GradScaler("cuda"); lossf = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
        print(f"[{job}] train pairs {len(rows)} (gold {len(tr_ids)}) | held-out {len(ho)} | epochs done {state['epoch']}/{CONFIG['epochs']} | elapsed {(time.time() - T0) / 60:.1f} min", flush=True)
        for ep in range(state["epoch"], CONFIG["epochs"]):
            if (time.time() - T0) / 60 > CONFIG["time_budget_min"] - 1.8:
                print(f"[{job}] out of time before epoch {ep}; checkpoint kept at epoch {state['epoch']}", flush=True)
                torch.save(model.state_dict(), model_path); json.dump(state, open(state_path, "w")); return False
            model.train(); order = np.random.RandomState(CONFIG["seed"] + ep).permutation(len(rows)); t1 = time.time(); losses = []
            for i in range(0, len(order), CONFIG["bs"]):
                b = [rows[j] for j in order[i:i + CONFIG["bs"]]]
                enc = tok([x for x, _ in b], return_tensors="pt", padding=True, truncation=True, max_length=CONFIG["max_len"]).to(0)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = lossf(model(**enc), torch.tensor([y for _, y in b], device=0))
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); losses.append(loss.item())
            state["epoch"] = ep + 1
            torch.save(model.state_dict(), model_path); json.dump(state, open(state_path, "w"))
            print(f"[{job}] epoch {ep + 1}: loss {np.mean(losses):.3f} | {time.time() - t1:.0f}s | elapsed {(time.time() - T0) / 60:.1f} min", flush=True)
        # predictions
        model.eval()
        @torch.no_grad()
        def predict(texts, bs=32):
            P = np.zeros((len(texts), K), np.float32)
            for i in range(0, len(texts), bs):
                enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=CONFIG["max_len"]).to(0)
                with torch.autocast("cuda", dtype=torch.float16):
                    P[i:i + bs] = torch.softmax(model(**enc).float(), -1).cpu().numpy()
            return P
        if job == "full":
            P = predict(test_text); np.save(f"{WORK}/textclf_e5_test.npy", P)
            pd.DataFrame({"trace_id": test.trace_id}).to_csv(f"{WORK}/textclf_e5_test_ids.csv", index=False)
            print(f"[full] test predictions {P.shape}", flush=True)
        else:
            texts = [mach_text[t] or gold_text[t] for t in ho.trace_id]; P = predict(texts); y = y_all[train.rfold == int(job[-1])]
            top = np.argsort(-P, 1)[:, :3]; hit = top == y[:, None]; sc = np.where(hit.any(1), 1 / (hit.argmax(1) + 1), 0).mean()
            n_m = sum(1 for t in ho.trace_id if mach_text[t])
            print(f"[{job}] OOF on machine transcripts ({n_m}/{len(ho)} machine) MAP@3 {sc:.4f} top1 {(top[:, 0] == y).mean():.3f}", flush=True)
            np.save(f"{WORK}/textclf_e5_oof_{job}.npy", P); pd.DataFrame({"trace_id": ho.trace_id}).to_csv(f"{WORK}/textclf_e5_oof_{job}_ids.csv", index=False)
        state["done"] = True; json.dump(state, open(state_path, "w"))
        if os.path.exists(model_path):
            os.remove(model_path)  # finished jobs ship only their predictions (1.1 GB checkpoints are not needed downstream)
        del model; torch.cuda.empty_cache(); return True

    for job in CONFIG["jobs"]:
        if (time.time() - T0) / 60 > CONFIG["time_budget_min"] - 3.0:
            print(f"stopping before job {job}: elapsed {(time.time() - T0) / 60:.1f} min", flush=True); break
        if not run_job(job):
            break
    print(f"run finished in {(time.time() - T0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
