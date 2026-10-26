"""Put the competition data on the DGX under data/competition_data (competition use only: never commit or redistribute it).

  python dgx/fetch_data.py --source hf                        # host's gated HF mirror (run `hf auth login` first; access approved by the host)
  python dgx/fetch_data.py --source kaggle --kaggle-user <you> # CSVs via the Kaggle API + image tars from the private pack kernel
  python dgx/fetch_data.py --check                             # only verify what is there
Kaggle's bulk zip is broken (22 bytes) and per-image downloads get 429-limited, so the kaggle route runs kernels/pack_images_v2 (CPU,
private) which tars train/test/question images + a per-question unlabelled subset, then downloads its output.
"""
from __future__ import annotations

import argparse, json, os, pathlib, re, shutil, subprocess, sys, tarfile, time, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
COMP = "misconception-detection-in-k-12-student-math-workings"
HF_REPO = "colearnlab/misconception-detection"
CSVS = ["train.csv", "test.csv", "unlabelled.csv", "taxonomy_v1.csv", "sample_submission.csv"]


def check(dst: pathlib.Path) -> bool:
    import pandas as pd
    ok = True
    for f in CSVS[:4]:
        if not (dst / f).exists():
            print("MISSING", dst / f); ok = False
    if not ok:
        return False
    tr, te, tax = pd.read_csv(dst / "train.csv"), pd.read_csv(dst / "test.csv"), pd.read_csv(dst / "taxonomy_v1.csv")
    print(f"train {len(tr)} rows (expect 1500) | test {len(te)} (expect 3498) | taxonomy {len(tax)} codes (expect 75)")
    for split, df in [("train", tr), ("test", te)]:
        miss = [f for f in df.image_file if not (dst / "images" / split / f).exists()]
        print(f"images/{split}: {len(df) - len(miss)}/{len(df)} present"); ok &= not miss
    qf = {f for d in (tr, te) for f in d.question_image_file.dropna().astype(str) if f}
    qm = [f for f in qf if not (dst / "images" / "questions" / f).exists()]
    print(f"images/questions: {len(qf) - len(qm)}/{len(qf)} present"); ok &= not qm
    un = dst / "images" / "unlabelled"
    print(f"images/unlabelled: {len(os.listdir(un)) if un.exists() else 0} files (a subset is enough)")
    return ok and len(tr) == 1500 and len(te) == 3498


def from_hf(dst: pathlib.Path, with_unlabelled: bool):
    from huggingface_hub import snapshot_download
    stage = ROOT / "data" / "hf_stage"
    pats = None if with_unlabelled else ["*.csv", "*train*", "*test*", "*question*"]
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=str(stage), allow_patterns=pats, max_workers=8)
    hits = sorted(stage.rglob("train.csv"), key=lambda p: len(p.parts))
    assert hits, f"train.csv not found under {stage}"
    src = hits[0].parent
    for p in src.iterdir():
        t = dst / p.name
        if not t.exists():
            shutil.move(str(p), str(t))
    for z in list(dst.rglob("*.zip")) + list(dst.rglob("*.tar")):
        unpack(z, z.parent)


def unpack(p: pathlib.Path, into: pathlib.Path):
    print("unpacking", p.name, flush=True)
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z: z.extractall(into)
    else:
        with tarfile.open(p) as t: t.extractall(into, filter="data")
    p.unlink()


def kaggle(*args, retries=6):
    for i in range(retries):
        r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
        out = r.stdout + r.stderr
        if r.returncode == 0:
            return out
        if "429" in out or "Too Many" in out or "timed out" in out or "503" in out:
            time.sleep(30 * (i + 1)); continue
        raise RuntimeError(out)
    raise RuntimeError(out)


def from_kaggle(dst: pathlib.Path, user: str, per_q: int):
    for f in CSVS:
        if not (dst / f).exists():
            kaggle("competitions", "download", "-c", COMP, "-f", f"competition_data/{f}", "-p", str(dst))
            for z in dst.glob(f"{f}*.zip"):
                unpack(z, dst)
    kdir = ROOT / "kernels" / "pack_images_v2"; meta = json.load(open(kdir / "kernel-metadata.json"))
    ref = f"{user}/{meta['id'].split('/')[1]}"
    if ref != meta["id"]:
        meta["id"] = ref; json.dump(meta, open(kdir / "kernel-metadata.json", "w"), indent=2)
    stage = ROOT / "data" / "kaggle_stage"; stage.mkdir(parents=True, exist_ok=True)
    if not list(stage.glob("images_*.tar")):
        src = (kdir / "pack_images_v2.py").read_text()
        (kdir / "pack_images_v2.py").write_text(re.sub(r"^PER_Q = \d+", f"PER_Q = {per_q}", src, flags=re.M))
        print(kaggle("kernels", "push", "-p", str(kdir)))
        for _ in range(30):            # right after a push, status can still describe the previous version
            st = kaggle("kernels", "status", ref).upper()
            if any(k in st for k in ("QUEUED", "RUNNING", "ERROR")): break
            time.sleep(20)
        while True:
            st = kaggle("kernels", "status", ref).upper()
            print(time.strftime("%H:%M:%S"), st.strip()[-80:], flush=True)
            if "COMPLETE" in st: break
            if "ERROR" in st or "CANCEL" in st: raise RuntimeError(st)
            time.sleep(60)
        print(kaggle("kernels", "output", ref, "-p", str(stage)))
    for t in stage.glob("images_*.tar"):
        with tarfile.open(t) as tf: tf.extractall(dst / "images", filter="data")
    for c in stage.glob("unlabelled_subset*.csv"):
        (ROOT / "results").mkdir(exist_ok=True); shutil.copy(c, ROOT / "results" / "unlabelled_subset.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hf", "kaggle"], default="hf")
    ap.add_argument("--out", default=str(ROOT / "data" / "competition_data"))
    ap.add_argument("--kaggle-user", default=os.environ.get("KAGGLE_USERNAME", "koushikrudra"))
    ap.add_argument("--per-question", type=int, default=40, help="kaggle route: unlabelled images packed per test question")
    ap.add_argument("--no-unlabelled", action="store_true", help="hf route: skip the 4.7 GB unlabelled images")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    dst = pathlib.Path(a.out); dst.mkdir(parents=True, exist_ok=True)
    if not a.check:
        from_hf(dst, not a.no_unlabelled) if a.source == "hf" else from_kaggle(dst, a.kaggle_user, a.per_question)
    sys.exit(0 if check(dst) else 1)


if __name__ == "__main__":
    main()
