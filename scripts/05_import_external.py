"""Optional - import an external YOLO-format dataset (e.g. from Kaggle/Roboflow) and
remap its classes to our 5 classes, so it can be merged with our own images.

Usage:
  python scripts/05_import_external.py --src path/to/downloaded_dataset
Images land in dataset_raw_images/ and labels in dataset_raw_labels/ (prefix ext_),
then run 02_split_dataset.py as usual.  Classes we do not use are dropped; images
left with no boxes are skipped.
"""
import argparse, yaml
from pathlib import Path
from PIL import Image

OURS = {"Car": 0, "Bicycle": 1, "Bus": 2, "Truck": 3, "Motorcycle": 4}
ALIAS = {  # lower-case external name -> our class
    "car": "Car", "cars": "Car", "sedan": "Car", "suv": "Car", "van": "Car", "taxi": "Car",
    "bicycle": "Bicycle", "cycle": "Bicycle",
    "bus": "Bus",
    "truck": "Truck", "lorry": "Truck", "pickup": "Truck",
    "motorcycle": "Motorcycle", "motorbike": "Motorcycle", "scooter": "Motorcycle",
    "two wheeler": "Motorcycle", "two-wheeler": "Motorcycle", "2-wheeler": "Motorcycle",
}
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--yaml", default=None, help="path to the dataset yaml (default: auto-detect)")
ap.add_argument("--max_side", type=int, default=1280)
a = ap.parse_args()

src = Path(a.src)
yml = Path(a.yaml) if a.yaml else next(src.rglob("*.yaml"))
names = yaml.safe_load(open(yml))["names"]
names = list(names.values()) if isinstance(names, dict) else list(names)
mapping = {i: OURS[ALIAS[n.lower()]] for i, n in enumerate(names) if n.lower() in ALIAS}
print("class mapping:", {names[i]: j for i, j in mapping.items()})
print("dropped:", [n for i, n in enumerate(names) if i not in mapping])

Path("dataset_raw_images").mkdir(exist_ok=True); Path("dataset_raw_labels").mkdir(exist_ok=True)
kept = 0
for lbl in src.rglob("labels/**/*.txt"):
    rows = []
    for l in lbl.read_text().splitlines():
        p = l.split()
        if len(p) >= 5 and int(p[0]) in mapping:
            rows.append(" ".join([str(mapping[int(p[0])])] + p[1:5]))
    if not rows: continue
    img = next((i for e in (".jpg", ".jpeg", ".png", ".bmp") for i in
                [Path(str(lbl).replace("labels", "images", 1)).with_suffix(e)] if i.exists()), None)
    if img is None: continue
    stem = f"ext_{lbl.parent.name}_{lbl.stem}"
    im = Image.open(img).convert("RGB"); im.thumbnail((a.max_side, a.max_side))
    im.save(f"dataset_raw_images/{stem}.jpg", quality=92)
    Path(f"dataset_raw_labels/{stem}.txt").write_text("\n".join(rows) + "\n"); kept += 1
print(f"imported {kept} images")
