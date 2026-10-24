"""Download train/test/question images named in the competition CSVs via the Kaggle API (threaded, resumable).

Usage: python fetch_images.py <data_root> [splits...]   e.g.  python fetch_images.py E:/x/competition_data questions test train
"""
import os, sys, time, pathlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

assert os.environ.get("KAGGLE_API_TOKEN"), "set KAGGLE_API_TOKEN in the environment first"
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "misconception-detection-in-k-12-student-math-workings"
root = pathlib.Path(sys.argv[1])
splits = sys.argv[2:] or ["questions", "test", "train"]
api = KaggleApi(); api.authenticate()

jobs = []
if "questions" in splits:
    names = set()
    for f in ["train.csv", "test.csv", "unlabelled.csv"]:
        df = pd.read_csv(root / f, usecols=["question_image_file"])
        names |= set(df["question_image_file"].dropna().astype(str))
    jobs += [("questions", n) for n in sorted(names) if n]
for s in ["test", "train"]:
    if s in splits:
        df = pd.read_csv(root / f"{s}.csv", usecols=["image_file"])
        jobs += [(s, n) for n in df["image_file"].astype(str)]
print("jobs:", len(jobs), flush=True)


def fetch(job):
    split, name = job
    target = root / "images" / split / name
    if target.exists() and target.stat().st_size > 0:
        return "skip"
    target.parent.mkdir(parents=True, exist_ok=True)
    rel = f"competition_data/images/{split}/{name}"
    for attempt in range(5):
        try:
            api.competition_download_file(COMP, rel, path=str(target.parent), quiet=True)
            if target.exists() and target.stat().st_size > 0:
                return "ok"
        except Exception as e:  # noqa
            err = str(e)[:120]
            time.sleep(3 * (attempt + 1))
    return "fail:" + rel


t0 = time.time(); n_ok = n_skip = n_fail = 0
with ThreadPoolExecutor(6) as pool:
    futs = [pool.submit(fetch, j) for j in jobs]
    for i, f in enumerate(as_completed(futs), 1):
        r = f.result()
        if r == "ok": n_ok += 1
        elif r == "skip": n_skip += 1
        else:
            n_fail += 1; print(r, flush=True)
        if i % 100 == 0:
            el = time.time() - t0
            print(f"{i}/{len(jobs)} ok={n_ok} skip={n_skip} fail={n_fail} {el/60:.1f}min ETA {el/i*(len(jobs)-i)/60:.1f}min", flush=True)
print("DONE", n_ok, n_skip, n_fail)
