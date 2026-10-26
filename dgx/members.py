"""CPU members built on the reader's transcripts (and, optionally, the teacher's unlabelled pseudo-labels) -> members/<tag>_{train,test}.npy.

  python dgx/members.py --data data/competition_data --out results --members members [--pseudo results/teacher_label.csv]
Members (76 columns, class order = sorted taxonomy ids + NONE, OOF on the shared 5 folds):
  qamem   : (question, student's final answer) memory. Entries: train rows of the other folds, keyed by the gold final answer AND by the
            reader's final answer. Queries use the reader's final answer (what test has). Each test row queries ONE fold memory
            (round-robin within its question), so test coverage and pseudo-entry density equal the OOF rows' (averaging the 5 memories
            would give test the union: higher coverage than the stack weights were fitted on).
  qamem_ps: the same + teacher-labelled unlabelled rows (soft labels, weight --ps-weight), fold-aware: the fold-k memory only holds pseudo
            rows with efold == k (their teacher never saw fold k's labels).
  tfidf   : TF-IDF word+char LR on question context + transcript (src/tfidf_member.py), trained on gold + machine copies, scored on machine text.
"""
from __future__ import annotations

import argparse, json, pathlib, subprocess, sys
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import map3, top3_from_proba, make_folds, Priors, oof_priors  # noqa: E402
from answers import norm_answer, _num  # noqa: E402
from reader_lib import gold_final  # noqa: E402


def ans_key(f):
    """Normalised answer; numeric answers keyed by value so 1/2 == 0.5 == 0,50 (same rule as analysis/public_stack.py)."""
    if not isinstance(f, str):
        return None
    n = norm_answer(f)
    if not n or n in ("?", "none"):
        return None
    v = _num(n)
    return f"num:{v:.6g}" if v is not None else n


def build_memory(entries):
    """entries: iterable of (question_id, key, vector, weight) -> {(q, key): summed weighted vector}."""
    mem = {}
    for q, k, v, w in entries:
        if k is None:
            continue
        mem[(q, k)] = mem.get((q, k), 0) + w * v
    return mem


def query(mem, qids, keys, K):
    M = np.zeros((len(qids), K), np.float32)
    for i, (q, k) in enumerate(zip(qids, keys)):
        v = mem.get((q, k)) if k is not None else None
        if v is not None and np.sum(v) > 0:
            M[i] = v / np.sum(v)
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--members", default=str(ROOT / "members"))
    ap.add_argument("--pseudo", default=None)
    ap.add_argument("--ps-weight", type=float, default=0.5)
    ap.add_argument("--skip-tfidf", action="store_true")
    a = ap.parse_args()
    out, mdir = pathlib.Path(a.out), pathlib.Path(a.members); mdir.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(f"{a.data}/train.csv"); te = pd.read_csv(f"{a.data}/test.csv"); tax = pd.read_csv(f"{a.data}/taxonomy_v1.csv")
    classes = sorted(set(tax.id) | {"NONE"}); c2i = {c: i for i, c in enumerate(classes)}; K = len(classes)
    y = tr.root_code.values; y_idx = tr.root_code.map(c2i).values
    folds = make_folds(tr, 5, 42); fold = np.zeros(len(tr), int)
    for k, (_, va) in enumerate(folds):
        fold[va] = k
    ro = pd.read_csv(out / "reader_oof_all.csv").set_index("trace_id").reindex(tr.trace_id)
    rt = pd.read_csv(out / "reader_test.csv").set_index("trace_id").reindex(te.trace_id)
    q_tr = tr.question_id.values; q_te = te.question_id.values
    k_gold = [ans_key(gold_final(t)) for t in tr.transcription_steps]
    k_mach = [ans_key(f) for f in ro["final"]]
    k_test = [ans_key(f) for f in rt["final"]]
    onehot = np.eye(K, dtype=np.float32)
    te_fold = te.groupby("question_id").cumcount().values % 5       # test row -> the one fold memory it queries
    oof_q, _ = oof_priors(tr, folds, classes, 8, 16); P_te_q, _ = Priors(classes, 8, 16).fit(tr).predict(te)

    def train_entries(idx):
        for i in idx:
            yield q_tr[i], k_gold[i], onehot[y_idx[i]], 1.0
            if k_mach[i] is not None and k_mach[i] != k_gold[i]:
                yield q_tr[i], k_mach[i], onehot[y_idx[i]], 1.0

    ps_entries = {k: [] for k in range(5)}
    if a.pseudo:
        from teacher_label import probs_matrix
        ps = pd.read_csv(a.pseudo); P = probs_matrix(ps, classes)
        ru = pd.read_csv(out / "reader_unlabelled.csv").set_index("trace_id") if (out / "reader_unlabelled.csv").exists() else None
        for i, r in enumerate(ps.itertuples()):
            f = ru.loc[r.trace_id, "final"] if ru is not None and r.trace_id in ru.index else r.t_final   # reader final = noise-matched with test
            ps_entries[int(r.efold)].append((r.question_id, ans_key(f), P[i].astype(np.float32), a.ps_weight))
        print(f"pseudo entries per efold: {[len(v) for v in ps_entries.values()]} | keys from reader: {ru is not None}")

    report = {}
    for tag, use_ps in [("qamem", False), ("qamem_ps", True)]:
        if use_ps and not a.pseudo:
            continue
        A_tr = np.zeros((len(tr), K), np.float32); A_te = np.zeros((len(te), K), np.float32)
        for k, (trn, va) in enumerate(folds):
            ents = list(train_entries(trn)) + (ps_entries[k] if use_ps else [])
            mem = build_memory(ents)
            A_tr[va] = query(mem, q_tr[va], [k_mach[i] for i in va], K)
            ti = np.where(te_fold == k)[0]
            A_te[ti] = query(mem, q_te[ti], [k_test[i] for i in ti], K)
        cov = A_tr.sum(1) > 0
        report[tag] = dict(oof_coverage=float(cov.mean()), test_coverage=float((A_te.sum(1) > 0).mean()),
                           top1_on_covered=float((A_tr[cov].argmax(1) == y_idx[cov]).mean()) if cov.any() else None,
                           map3_with_prior_tiebreak=map3(y, top3_from_proba(A_tr + 1e-6 * oof_q, classes)))
        np.save(mdir / f"{tag}_train.npy", A_tr + 1e-6 * oof_q); np.save(mdir / f"{tag}_test.npy", A_te + 1e-6 * P_te_q)
    print(json.dumps(report, indent=1))
    json.dump(report, open(out / "members_report.json", "w"), indent=1)
    if not a.skip_tfidf:
        subprocess.run([sys.executable, str(ROOT / "src" / "tfidf_member.py"), a.data, str(mdir), "--reader-oof", str(out / "reader_oof_all.csv"),
                        "--reader-test", str(out / "reader_test.csv")], check=True)


if __name__ == "__main__":
    main()
