"""Write results/dataset_stats.csv (images and boxes per class and split)."""
from collections import Counter
from pathlib import Path
import pandas as pd
names = Path("classes.txt").read_text().split()
rows = []
for s in ("train", "val", "test"):
    c, imgs = Counter(), 0
    for f in Path(f"dataset/labels/{s}").glob("*.txt"):
        imgs += 1
        for l in f.read_text().splitlines():
            if l.strip(): c[int(l.split()[0])] += 1
    rows.append({"split": s, "images": imgs, **{n: c[i] for i, n in enumerate(names)}, "total_boxes": sum(c.values())})
Path("results").mkdir(exist_ok=True)
df = pd.DataFrame(rows); df.to_csv("results/dataset_stats.csv", index=False); print(df.to_string(index=False))
