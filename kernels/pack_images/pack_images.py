# Pack the labelled competition images (train/test/questions) + a random 2,000-image sample of the
# unlabelled pool into tar files under /kaggle/working so they can be fetched with `kaggle kernels output`.
# CPU only, a few minutes. Output stays private to the account (competition data must not be redistributed).
import os, glob, tarfile, random, time
import pandas as pd

t0 = time.time()
root = glob.glob("/kaggle/input/**/competition_data", recursive=True)
root = root[0] if root else os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
print("root:", root)
for d in ["train", "test", "questions", "unlabelled"]:
    p = os.path.join(root, "images", d)
    print(d, len(os.listdir(p)) if os.path.isdir(p) else "MISSING")

def pack(name, members):
    out = f"/kaggle/working/{name}.tar"
    with tarfile.open(out, "w") as tf:
        for src, arc in members:
            tf.add(src, arcname=arc)
    print(name, round(os.path.getsize(out) / 1e6, 1), "MB", f"{time.time() - t0:.0f}s", flush=True)

for split in ["questions", "test", "train"]:
    d = os.path.join(root, "images", split)
    files = sorted(os.listdir(d))
    pack(f"images_{split}", [(os.path.join(d, f), f"{split}/{f}") for f in files])

un = pd.read_csv(os.path.join(root, "unlabelled.csv"))
random.seed(42)
sample = un.sample(2000, random_state=42)
sample.to_csv("/kaggle/working/unlabelled_sample2000.csv", index=False)
d = os.path.join(root, "images", "unlabelled")
pack("images_unlabelled_sample2000", [(os.path.join(d, f), f"unlabelled/{f}") for f in sample["image_file"] if os.path.exists(os.path.join(d, f))])
for f in ["train.csv", "test.csv", "sample_submission.csv", "taxonomy_v1.csv"]:
    os.system(f"cp '{os.path.join(root, f)}' /kaggle/working/")
print("done", f"{time.time() - t0:.0f}s")
