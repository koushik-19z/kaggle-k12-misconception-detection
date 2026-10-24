"""Image geometry / EXIF orientation / brightness stats for train+test (CPU)."""
import sys, pathlib
from collections import Counter
import numpy as np, pandas as pd
from PIL import Image, ImageOps

root = pathlib.Path(sys.argv[1])
rows = []
for split in ["train", "test"]:
    df = pd.read_csv(root / f"{split}.csv")
    for f in df.image_file:
        p = root / "images" / split / f
        try:
            im = Image.open(p)
            exif = im.getexif()
            orient = exif.get(274, 1)
            w, h = im.size
            g = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((64, 64)), dtype=np.float32)
            rows.append(dict(split=split, w=w, h=h, orient=orient, mode=im.mode, fmt=im.format,
                             mean=g.mean(), std=g.std(), dark=(g < 80).mean()))
        except Exception as e:
            rows.append(dict(split=split, w=0, h=0, orient=-1, mode="ERR", fmt=str(e)[:30], mean=0, std=0, dark=0))
d = pd.DataFrame(rows)
for split, s in d.groupby("split"):
    print(f"== {split}: n={len(s)}")
    print("  sizes (w x h) top:", Counter(zip(s.w, s.h)).most_common(8))
    print("  landscape (w>h): %.3f | portrait: %.3f | square: %.3f" % ((s.w > s.h).mean(), (s.w < s.h).mean(), (s.w == s.h).mean()))
    print("  EXIF orientation:", s.orient.value_counts().to_dict())
    print("  max side:", s[["w", "h"]].max(axis=1).describe().round(0).to_dict())
    print("  brightness mean quantiles:", s["mean"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(0).to_dict(), "| dark-pixel share>0.5: %.3f" % (s.dark > 0.5).mean())
    print("  format:", s.fmt.value_counts().to_dict(), "| mode:", s["mode"].value_counts().to_dict())
d.to_csv(root.parent / "image_stats.csv", index=False)
