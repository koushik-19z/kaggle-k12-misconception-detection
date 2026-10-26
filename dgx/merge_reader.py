"""Merge reader outputs into the files the stack and the diagnosers read; print the reader report.

  python dgx/merge_reader.py --data data/competition_data --out results --members members
Inputs : results/reader_oof_rf{0,1,2}.csv, results/head_oof_rf{0,1,2}.npy (+ _ids.csv), results/reader_test.csv,
         results/head_test_rf{0,1,2}.npy (preferred) or results/head_test.npy (+ _ids.csv)
Outputs: results/reader_oof_all.csv and results/reader_test_gate.csv (train / test order, + head_pnone column for the gate),
         members/head_train.npy + members/head_test.npy (softmax probs, 76 columns), results/reader_report.json
"""
from __future__ import annotations

import argparse, json, pathlib, sys
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from reader_lib import ROOT, load_classes, cer, rfold_split  # noqa: E402
from common import map3, top3_from_proba  # noqa: E402
from answers import answers_match  # noqa: E402


def softmax(H):
    H = H.astype(np.float64); P = np.exp(H - H.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)


def load_head(out, name):
    p = out / f"head_{name}.npy"; q = out / f"head_{name}_ids.csv"
    if not (p.exists() and q.exists()):
        return {}
    return dict(zip(pd.read_csv(q).trace_id, softmax(np.load(p))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--members", default=str(ROOT / "members"))
    a = ap.parse_args()
    out, mem = pathlib.Path(a.out), pathlib.Path(a.members); mem.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(f"{a.data}/train.csv"); test = pd.read_csv(f"{a.data}/test.csv"); classes = load_classes(a.data)
    none_i = classes.index("NONE"); K = len(classes)
    parts, heads = [], {}
    for k in range(3):
        c = out / f"reader_oof_rf{k}.csv"
        if c.exists():
            parts.append(pd.read_csv(c))
        else:
            print("missing", c)
        heads.update(load_head(out, f"oof_rf{k}"))
    rep = {}
    if parts:
        oof = pd.concat(parts).drop_duplicates("trace_id").set_index("trace_id").reindex(train.trace_id)
        oof["head_pnone"] = [heads[t][none_i] if t in heads else np.nan for t in train.trace_id]
        oof.reset_index().to_csv(out / "reader_oof_all.csv", index=False)
        ok = oof["text"].notna().values
        fac = train.final_answer_correct.astype(str).str.lower().isin(["true", "1"]).values
        sym = np.array([answers_match(f, k) for f, k in zip(oof["final"].fillna(""), train.correct_answer)])
        cers = np.array([cer(t, g) if isinstance(t, str) else np.nan for t, g in zip(oof["text"], train.transcription_steps)])
        rep.update(oof_rows=int(ok.sum()), cer_mean=float(np.nanmean(cers)), cer_median=float(np.nanmedian(cers)),
                   flag_acc=float(((oof.match_flag == "YES").values[ok] == fac[ok]).mean()),
                   pmatch_acc=float(((oof.p_match.fillna(0.5) > 0.5).values[ok] == fac[ok]).mean()),
                   sym_exact_acc=float(((sym == 2)[ok] == fac[ok]).mean()), cut_share=float(oof["cut"].fillna(0).values[ok].mean()))
        per_fold = {}
        rf = rfold_split(train)
        for k in range(3):
            m = ok & (rf == k)
            if m.any():
                per_fold[f"rf{k}"] = dict(n=int(m.sum()), cer=float(np.nanmean(cers[m])), flag_acc=float(((oof.match_flag == "YES").values[m] == fac[m]).mean()))
        rep["per_fold"] = per_fold
    if heads:
        P = np.stack([heads.get(t, np.full(K, 1.0 / K)) for t in train.trace_id]).astype(np.float32)
        np.save(mem / "head_train.npy", P)
        rep["head_oof_map3"] = map3(train.root_code, top3_from_proba(P, classes))
        rep["head_oof_coverage"] = float(np.mean([t in heads for t in train.trace_id]))
    # test head: the average of the rf0/rf1/rf2 heads when all three exist (the same 1,000-row models that produced the OOF head, so
    # the stack's head weight and the gate's head_pnone coefficient transfer); otherwise the star adapter's head
    hrf = [load_head(out, f"test_rf{k}") for k in range(3)]
    if all(hrf):
        ht = {t: np.mean([h[t] for h in hrf], axis=0) for t in hrf[0] if all(t in h for h in hrf)}; rep["test_head_source"] = "rf_average"
    else:
        ht = load_head(out, "test"); rep["test_head_source"] = "star"
    if ht:
        np.save(mem / "head_test.npy", np.stack([ht.get(t, np.full(K, 1.0 / K)) for t in test.trace_id]).astype(np.float32))
        rep["head_test_coverage"] = float(np.mean([t in ht for t in test.trace_id]))
    rt = out / "reader_test.csv"
    if rt.exists():
        d = pd.read_csv(rt).drop_duplicates("trace_id").set_index("trace_id").reindex(test.trace_id)
        d["head_pnone"] = [ht[t][none_i] if t in ht else np.nan for t in test.trace_id]
        d.reset_index().to_csv(out / "reader_test_gate.csv", index=False)
        rep.update(test_rows=int(d["text"].notna().sum()), test_match_yes_share=float((d.match_flag == "YES").mean()),
                   test_sym_exact_share=float(np.mean([answers_match(f, k) == 2 for f, k in zip(d["final"].fillna(""), test.correct_answer)])))
    if not (heads and ht):
        # the stack needs aligned pairs: never leave a lone head_train.npy / head_test.npy in the members dir
        for f in ("head_train.npy", "head_test.npy"):
            (mem / f).unlink(missing_ok=True)
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(out / "reader_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
