# Pack train/test/question images + a per-question unlabelled subset into tars under /kaggle/working, fetched by dgx/fetch_data.py
# with `kaggle kernels output`. CPU only. The kernel and its output stay PRIVATE (competition data must not be redistributed).
# The unlabelled subset uses the same rule as dgx/teacher_label.py select_unlabelled(): up to PER_Q rows per test question, seed 42.
import os, glob, tarfile, time
import pandas as pd

PER_Q = 40
t0 = time.time()
hits = glob.glob("/kaggle/input/**/competition_data/train.csv", recursive=True) or glob.glob("/kaggle/input/**/train.csv", recursive=True)
root = os.path.dirname(hits[0]); print("root:", root)


def pack(name, members):
    out = f"/kaggle/working/{name}.tar"
    with tarfile.open(out, "w") as tf:
        for src, arc in members:
            if os.path.exists(src):
                tf.add(src, arcname=arc)
    print(name, len(members), "files", round(os.path.getsize(out) / 1e6, 1), "MB", f"{time.time() - t0:.0f}s", flush=True)


for split in ["questions", "test", "train"]:
    d = os.path.join(root, "images", split)
    pack(f"images_{split}", [(os.path.join(d, f), f"{split}/{f}") for f in sorted(os.listdir(d))])

test = pd.read_csv(os.path.join(root, "test.csv")); unl = pd.read_csv(os.path.join(root, "unlabelled.csv"))
u = unl[unl.question_id.isin(set(test.question_id))]
sub = u.sample(frac=1.0, random_state=42).groupby("question_id").head(PER_Q).sort_values(["question_id", "trace_id"]).reset_index(drop=True)
sub[["trace_id", "question_id", "image_file"]].to_csv("/kaggle/working/unlabelled_subset.csv", index=False)
print(f"unlabelled subset {len(sub)} rows over {sub.question_id.nunique()} questions", flush=True)
d = os.path.join(root, "images", "unlabelled")
pack("images_unlabelled_subset", [(os.path.join(d, f), f"unlabelled/{f}") for f in sub.image_file])
print("done", f"{time.time() - t0:.0f}s")
