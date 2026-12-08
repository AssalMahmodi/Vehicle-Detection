"""Step 4 - build report.pdf from the training runs (curves, tables, predictions)."""
import argparse, glob
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image, PageBreak)

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--results", default="results")
ap.add_argument("--notes", default="report_notes.md")
ap.add_argument("--wandb_url", default="")
ap.add_argument("--github_url", default="")
ap.add_argument("--out", default="report.pdf")
a = ap.parse_args()
R = Path(a.results); R.mkdir(exist_ok=True)
S = getSampleStyleSheet(); H1, H2, B = S["Heading1"], S["Heading2"], S["BodyText"]
cmp_df = pd.read_csv(R / "comparison.csv")
models = list(cmp_df["model"])

def fit(path, w=16):
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    return Image(str(path), width=w * cm, height=w * cm * ih / iw)

def table(df, fs=8):
    data = [list(df.columns)] + [[(f"{v:.3f}" if isinstance(v, float) else v) for v in r] for r in df.values]
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), fs),
                           ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")])]))
    return t

# ---- own plots: loss / mAP curves of the three models --------------------------------
curves = {}
for m in models:
    f = Path(a.runs) / m / "results.csv"
    if f.exists():
        d = pd.read_csv(f); d.columns = [c.strip() for c in d.columns]; curves[m] = d
def plot(cols, title, fn):
    fig, ax = plt.subplots(1, len(cols), figsize=(11, 3.4))
    for axx, (c, t) in zip(ax if len(cols) > 1 else [ax], cols):
        for m, d in curves.items():
            if c in d: axx.plot(d["epoch"], d[c], label=m)
        axx.set_title(t); axx.set_xlabel("epoch"); axx.grid(alpha=.3); axx.legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(R / fn, dpi=130); plt.close(fig)
plot([("train/box_loss", "train box loss"), ("train/cls_loss", "train cls loss"), ("train/dfl_loss", "train dfl loss")],
     "Training losses", "train_loss.png")
plot([("val/box_loss", "val box loss"), ("val/cls_loss", "val cls loss"), ("val/dfl_loss", "val dfl loss")],
     "Validation losses", "val_loss.png")
plot([("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall"),
      ("metrics/mAP50(B)", "mAP@0.5"), ("metrics/mAP50-95(B)", "mAP@0.5:0.95")],
     "Validation metrics", "val_metrics.png")
fig, ax = plt.subplots(figsize=(6, 3.4))
x = range(len(models)); w = .38
ax.bar([i - w / 2 for i in x], cmp_df["mAP50"], w, label="mAP@0.5")
ax.bar([i + w / 2 for i in x], cmp_df["mAP50_95"], w, label="mAP@0.5:0.95")
ax.set_xticks(list(x)); ax.set_xticklabels(models); ax.legend(); ax.grid(alpha=.3, axis="y")
ax.set_title("Test-set comparison"); fig.tight_layout(); fig.savefig(R / "test_bar.png", dpi=130); plt.close(fig)

# ---- document ---------------------------------------------------------------------
doc = SimpleDocTemplate(a.out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm)
st = [Paragraph("Vehicle Detection with YOLOv8 - Fine-tuning Report", S["Title"]),
      Paragraph("Deep Learning course - Assignment 5", B)]
if a.github_url: st.append(Paragraph(f"GitHub: {a.github_url}", B))
if a.wandb_url: st.append(Paragraph(f"Weights &amp; Biases: {a.wandb_url}", B))

stats = R / "dataset_stats.csv"
st += [Paragraph("1. Dataset and labeling", H1),
       Paragraph("Traffic-camera images were annotated with bounding boxes for 5 classes "
                 "(Car, Bicycle, Bus, Truck, Motorcycle). Annotation started from COCO-pretrained "
                 "YOLOv8x pseudo-labels that were reviewed and corrected manually in a labeling tool, "
                 "and the data were split 70/20/10 into train / validation / test.", B)]
if stats.exists():
    st += [Spacer(1, 6), table(pd.read_csv(stats), 9)]
st += [Paragraph("2. Method", H1),
       Paragraph(f"Ultralytics YOLOv8 {', '.join(models)} were fine-tuned from COCO-pretrained weights "
                 "(same data, image size 640, same hyper-parameters, early stopping). Training/validation losses and "
                 "metrics were tracked with Weights &amp; Biases.", B),
       Paragraph("3. Results on the test split", H1), table(cmp_df.iloc[:, :9]), Spacer(1, 8)]
ap_cols = [c for c in cmp_df.columns if c.startswith("AP50_")]
if ap_cols: st += [Paragraph("Per-class AP@0.5:", B), table(cmp_df[["model"] + ap_cols])]
best = cmp_df.sort_values("mAP50_95", ascending=False).iloc[0]
fast = cmp_df.sort_values("inference_ms").iloc[0]
st += [Spacer(1, 8), fit(R / "test_bar.png", 11),
       Paragraph(f"The best model by mAP@0.5:0.95 is <b>{best['model']}</b> ({best['mAP50_95']:.3f}); "
                 f"the fastest is <b>{fast['model']}</b> ({fast['inference_ms']:.1f} ms/img).", B), PageBreak(),
       Paragraph("4. Loss and accuracy curves", H1)]
for fn in ("train_loss.png", "val_loss.png", "val_metrics.png"):
    st += [fit(R / fn, 17), Spacer(1, 6)]
st += [PageBreak(), Paragraph("5. Confusion matrices and example outputs", H1)]
for m in models:
    cm_ = Path(a.runs) / f"{m}_test" / "confusion_matrix_normalized.png"
    if cm_.exists(): st += [Paragraph(f"{m} - normalized confusion matrix (test)", H2), fit(cm_, 9)]
    preds = sorted(glob.glob(f"{a.runs}/{m}_pred/*.jpg"))[:4]
    if preds:
        st.append(Paragraph(f"{m} - predictions on test images", H2))
        for p in preds: st += [fit(p, 12), Spacer(1, 4)]
    st.append(PageBreak())
st.append(Paragraph("6. Discussion", H1))
notes = Path(a.notes)
for para in (notes.read_text().split("\n\n") if notes.exists() else ["(write your analysis in report_notes.md)"]):
    st.append(Paragraph(para.replace("\n", " "), B)); st.append(Spacer(1, 4))
doc.build(st); print("wrote", a.out)
