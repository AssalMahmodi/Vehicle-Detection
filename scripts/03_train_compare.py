"""Step 3 - fine-tune YOLOv8 small / medium / large and compare them on the TEST split.

Metrics are logged to Weights & Biases (ultralytics' built-in wandb callback logs
train/val losses, precision, recall, mAP per epoch).  A summary table of the three
models on the test split is logged as well and saved to results/comparison.csv.
"""
import argparse, json, time
from pathlib import Path
import pandas as pd
from ultralytics import YOLO, settings

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data.yaml")
ap.add_argument("--models", nargs="+", default=["yolov8s", "yolov8m", "yolov8l"])
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--patience", type=int, default=20)
ap.add_argument("--project", default="runs")
ap.add_argument("--wandb_project", default="vehicle-yolov8")
ap.add_argument("--no_wandb", action="store_true")
a = ap.parse_args()

use_wandb = not a.no_wandb
settings.update({"wandb": use_wandb})
Path("results").mkdir(exist_ok=True)
rows, wb = [], None
if use_wandb:
    import wandb

for m in a.models:
    if use_wandb:
        import os; os.environ["WANDB_PROJECT"] = a.wandb_project
    model = YOLO(f"{m}.pt")                      # COCO-pretrained -> fine-tuning
    t0 = time.time()
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                patience=a.patience, project=a.project, name=m, exist_ok=True,
                seed=0, plots=True)
    train_min = (time.time() - t0) / 60
    best = YOLO(f"{a.project}/{m}/weights/best.pt")
    r = best.val(data=a.data, split="test", imgsz=a.imgsz, project=a.project,
                 name=f"{m}_test", exist_ok=True, plots=True)
    names = r.names
    row = dict(model=m, params_M=round(sum(p.numel() for p in best.model.parameters()) / 1e6, 1),
               precision=r.box.mp, recall=r.box.mr, mAP50=r.box.map50, mAP50_95=r.box.map,
               inference_ms=r.speed["inference"], train_minutes=round(train_min, 1))
    for i, ap50 in zip(r.box.ap_class_index, r.box.ap50):
        row[f"AP50_{names[int(i)]}"] = float(ap50)
    rows.append(row)
    print(row)
    # predictions on test images (for the report)
    best.predict(f"dataset/images/test", conf=0.25, save=True, project=a.project,
                 name=f"{m}_pred", exist_ok=True)
    if use_wandb and wandb.run is not None:
        wandb.log({f"test/{k}": v for k, v in row.items() if k != "model"})
        wandb.finish()

df = pd.DataFrame(rows).round(4)
df.to_csv("results/comparison.csv", index=False)
print(df.to_string(index=False))
if use_wandb:
    run = wandb.init(project=a.wandb_project, name="comparison", job_type="summary")
    run.log({"test_comparison": wandb.Table(dataframe=df)})
    run.finish()
