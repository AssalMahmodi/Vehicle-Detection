"""Step 2 - split labeled images into train / val / test (70/20/10) in YOLO layout."""
import argparse, random, shutil
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--images", default="dataset_raw_images")
ap.add_argument("--labels", default="dataset_raw_labels")
ap.add_argument("--out", default="dataset")
ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.2, 0.1])
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

imgs = sorted(Path(a.images).glob("*.jpg"))
lab = lambda p: Path(a.labels) / f"{p.stem}.txt"
imgs = [p for p in imgs if lab(p).exists()]
assert imgs, "no labeled images found"

def classes(p):
    return {int(l.split()[0]) for l in lab(p).read_text().splitlines() if l.strip()}

# Images that contain rare classes are distributed first, so every split sees them.
freq = Counter(c for p in imgs for c in classes(p))
rare_first = sorted(imgs, key=lambda p: min((freq[c] for c in classes(p)), default=10**9))
rng = random.Random(a.seed)
buckets = {}
for p in rare_first:
    key = min(((freq[c], c) for c in classes(p)), default=(10**9, -1))[1]
    buckets.setdefault(key, []).append(p)
order = []
for k in sorted(buckets, key=lambda k: freq.get(k, 10**9)):
    rng.shuffle(buckets[k]); order += buckets[k]

n = len(order); n_tr = round(a.ratios[0] * n); n_va = round(a.ratios[1] * n)
# deal round-robin by pattern to keep rare classes in all splits
split_of = {}
pattern = ["train"] * 7 + ["val"] * 2 + ["test"] * 1
for i, p in enumerate(order):
    split_of[p] = pattern[i % 10]
out = Path(a.out)
if out.exists(): shutil.rmtree(out)
stats = {s: Counter() for s in ("train", "val", "test")}
count = Counter()
for p, s in split_of.items():
    (out / "images" / s).mkdir(parents=True, exist_ok=True)
    (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    shutil.copy(p, out / "images" / s / p.name)
    shutil.copy(lab(p), out / "labels" / s / lab(p).name)
    count[s] += 1
    for l in lab(p).read_text().splitlines():
        if l.strip(): stats[s][int(l.split()[0])] += 1
names = Path("classes.txt").read_text().split()
print("images:", dict(count))
for s in stats:
    print(s, {names[c]: stats[s][c] for c in range(len(names))})
