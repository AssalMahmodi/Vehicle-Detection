"""Step 1 - pre-annotate images with a COCO-pretrained YOLOv8 model.

The pseudo-labels are only a STARTING POINT. Open the images + labels in a
labeling tool (labelImg / CVAT / Roboflow / Label Studio), correct wrong or
missing boxes, then continue with step 2.

Output: dataset_raw_labels/<image>.txt  (YOLO format: cls cx cy w h, normalized)
        dataset_raw_labels/classes.txt  (needed by labelImg)
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

# COCO id -> our id.  Our classes: 0 Car 1 Bicycle 2 Bus 3 Truck 4 Motorcycle
COCO2OURS = {2: 0, 1: 1, 5: 2, 7: 3, 3: 4}

ap = argparse.ArgumentParser()
ap.add_argument("--images", default="dataset_raw_images")
ap.add_argument("--out", default="dataset_raw_labels")
ap.add_argument("--model", default="yolov8x.pt")
ap.add_argument("--conf", type=float, default=0.30)
a = ap.parse_args()

out = Path(a.out); out.mkdir(exist_ok=True)
(out / "classes.txt").write_text(Path("classes.txt").read_text())
model = YOLO(a.model)
n_boxes = 0
for img in sorted(Path(a.images).glob("*.jpg")):
    r = model.predict(str(img), conf=a.conf, verbose=False)[0]
    lines = []
    for c, xywhn in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
        if int(c) in COCO2OURS:
            lines.append(f"{COCO2OURS[int(c)]} " + " ".join(f"{v:.6f}" for v in xywhn))
    (out / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    n_boxes += len(lines)
print(f"done: {n_boxes} pseudo-boxes written to {out}/ -> now REVIEW them in a labeling tool")
