<div align="center">

# 🚗 Vehicle Detection with YOLOv8

### Fine-tuning YOLOv8 small / medium / large to detect cars, buses, trucks, motorcycles and bicycles in traffic-camera images

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-00FFFF.svg)
![W&B](https://img.shields.io/badge/Weights_&_Biases-tracked-FFBE00.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

Deep Learning course, Assignment 5

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [Highlights](#2-highlights)
3. [Pipeline at a Glance](#3-pipeline-at-a-glance)
4. [Repository Structure](#4-repository-structure)
5. [Dataset](#5-dataset)
6. [Models](#6-models)
7. [Installation](#7-installation)
8. [Step-by-Step Usage](#8-step-by-step-usage)
9. [Training Configuration](#9-training-configuration)
10. [Evaluation Metrics Explained](#10-evaluation-metrics-explained)
11. [Where to Find the Results](#11-where-to-find-the-results)
12. [Experiment Tracking with Weights & Biases](#12-experiment-tracking-with-weights--biases)
13. [Running Inference](#13-running-inference)
14. [Reproducibility](#14-reproducibility)
15. [Troubleshooting](#15-troubleshooting)
16. [Limitations](#16-limitations)
17. [Future Work](#17-future-work)
18. [Assignment Requirements and Where They Are Covered](#18-assignment-requirements-and-where-they-are-covered)
19. [References](#19-references)


---

## 1. Overview

Detecting and classifying vehicles is a core building block for traffic monitoring, vehicle counting, congestion analysis and smart-city applications. This project fine-tunes the **YOLOv8** object detector, pretrained on the COCO dataset, on a small custom dataset of traffic-camera images, so that it detects five vehicle classes:

| ID | Class      | Description                                      |
|----|------------|--------------------------------------------------|
| 0  | Car        | Passenger cars, taxis, SUVs, small vans          |
| 1  | Bicycle    | Bicycles, with or without a rider                |
| 2  | Bus        | Buses and minibuses                              |
| 3  | Truck      | Trucks, pickups and lorries                      |
| 4  | Motorcycle | Motorcycles and scooters, with or without rider  |

The project trains three model sizes (**YOLOv8s**, **YOLOv8m**, **YOLOv8l**) under identical conditions and compares them on accuracy (precision, recall, mAP), inference speed and model size. All training metrics are tracked with Weights & Biases, and a PDF report is generated automatically from the results of your own run.

## 2. Highlights

- **Semi-automatic annotation.** Images are pre-labeled with a COCO-pretrained YOLOv8x model and then reviewed and corrected manually in a labeling tool. This is much faster than drawing every box from scratch while keeping human-verified ground truth.
- **Rare-class-aware split.** The 70/20/10 train/validation/test split distributes images containing rare classes (bus, truck, bicycle, motorcycle) across all three subsets, so every class can be evaluated.
- **Fair model comparison.** The same data, image size, epochs, seed and early-stopping rule are used for all three models.
- **Full experiment tracking.** Per-epoch losses, precision, recall and mAP are logged to Weights & Biases, and a final comparison table is logged as well.
- **Automatic reporting.** One command generates a PDF with dataset statistics, comparison tables, learning curves, confusion matrices and sample predictions.
- **Colab-ready.** A notebook runs the entire pipeline on a free GPU.
- **Extensible.** An import script converts any external YOLO-format dataset (for example from Kaggle or Roboflow) to the five project classes so it can be merged with the base images.

## 3. Pipeline at a Glance

```
 raw images ──► 01_prelabel.py ──► manual review in labelImg / CVAT ──► dataset_raw_labels/
                                                                              │
                                                                              ▼
                                                  02_split_dataset.py (70 / 20 / 10)
                                                                              │
                                                                              ▼
                                               dataset/{images,labels}/{train,val,test}
                                                                              │
                                                                              ▼
                              03_train_compare.py: fine-tune YOLOv8s, YOLOv8m, YOLOv8l
                                       │                              │
                                       ▼                              ▼
                              Weights & Biases logs           results/comparison.csv
                                                                      │
                                                                      ▼
                                                        04_make_report.py ──► report.pdf
```

## 4. Repository Structure

```
vehicle-yolo/
├── dataset_raw_images/      # source images, converted to jpg
├── dataset_raw_labels/      # YOLO-format labels (one .txt per image) + classes.txt
├── dataset/                 # generated by step 2: images/ and labels/ for train, val, test
├── scripts/
│   ├── 00_dataset_stats.py      # counts images and boxes per class and split
│   ├── 01_prelabel.py           # pre-annotation with a COCO-pretrained model
│   ├── 02_split_dataset.py      # train / validation / test split
│   ├── 03_train_compare.py      # trains s/m/l, evaluates on test, logs to wandb
│   ├── 04_make_report.py        # builds report.pdf from the results
│   └── 05_import_external.py    # imports and remaps an external YOLO dataset
├── results/                 # generated: comparison table, plots, dataset statistics
├── runs/                    # generated: training runs and weights (not committed)
├── train_colab.ipynb        # full pipeline for Google Colab
├── data.yaml                # dataset configuration read by Ultralytics
├── classes.txt              # class names, one per line, in ID order
├── report_notes.md          # discussion text inserted into the PDF report
├── requirements.txt
└── README.md
```

## 5. Dataset

### 5.1 Source and content

The base dataset consists of **100 images** captured by fixed traffic cameras and dashcam-style viewpoints. It covers a variety of conditions:

- daytime and night-time scenes, including very dark frames where mostly headlights and tail lights are visible
- sparse and dense traffic on multi-lane roads
- close-up views of single vehicles and distant views of many small vehicles
- different original resolutions, all converted to JPEG with the longest side at most 1280 px

### 5.2 Annotation

- **Tool:** `<labelImg / CVAT / Roboflow / Label Studio>`
- **Format:** YOLO, one `.txt` file per image, one line per object:

  ```
  <class_id> <x_center> <y_center> <width> <height>
  ```

  All coordinates are normalized to the range 0 to 1 relative to the image size.
- **Workflow:**
  1. `scripts/01_prelabel.py` runs YOLOv8x with COCO weights and maps the COCO classes *car, bicycle, bus, truck, motorcycle* to the five project classes.
  2. Every image is then opened in the labeling tool; wrong boxes are fixed or deleted and missing vehicles are added.
  3. The corrected labels are stored in `dataset_raw_labels/`.

### 5.3 Labeling guidelines

- Draw one tight box around each visible vehicle, including partially occluded vehicles when roughly a third or more is visible.
- Vans and minibuses that look like passenger vehicles are labeled **Car**; larger passenger coaches are **Bus**.
- Pickups and delivery vehicles with a cargo area are labeled **Truck**.
- Scooters are labeled **Motorcycle**.
- Very small or blurry vehicles that cannot be identified reliably are skipped.

### 5.4 Train / validation / test split

The dataset is split **70 / 20 / 10** with a fixed random seed (42). Images are first grouped by their rarest class and then dealt across the three subsets, so rare classes appear in the training, validation and test sets. The exact class counts per split are written to `results/dataset_stats.csv` by `scripts/00_dataset_stats.py`.

> **Note:** traffic data is naturally imbalanced. Cars make up most of the boxes, while buses, trucks, bicycles and motorcycles are rare, so per-class metrics for the rare classes are noisy (see [Limitations](#16-limitations)).

### 5.5 Using an additional dataset

To enlarge the dataset, download any YOLO-format vehicle dataset (for example from Kaggle or Roboflow) and run:

```bash
python scripts/05_import_external.py --src path/to/downloaded_dataset
```

The script reads the dataset's YAML file, maps known class names (car, van, bus, truck, pickup, motorcycle, scooter, bicycle, ...) to the five project classes, drops all other classes, skips images that end up with no boxes, and copies the result into `dataset_raw_images/` and `dataset_raw_labels/` with an `ext_` prefix. Run the split script afterwards as usual.

## 6. Models

All models are Ultralytics **YOLOv8** detectors, initialized from COCO-pretrained weights and then fine-tuned. Transfer learning is essential here because 100 images are far too few to train a detector from scratch.

| Model   | Relative size | Characteristics                               |
|---------|---------------|-----------------------------------------------|
| YOLOv8s | Small         | Fastest, lowest memory use                    |
| YOLOv8m | Medium        | Balance between accuracy and speed            |
| YOLOv8l | Large         | Highest capacity, slowest, most memory        |

The exact parameter counts, accuracy and inference times measured in your own run are saved to `results/comparison.csv`.

## 7. Installation

### Requirements

- Python 3.10 or newer
- An NVIDIA GPU with CUDA for training (a free Google Colab T4 is sufficient)
- A free [Weights & Biases](https://wandb.ai) account for experiment tracking (optional, can be disabled)

### Local setup

```bash
git clone https://github.com/<USERNAME>/vehicle-yolo.git
cd vehicle-yolo
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Google Colab

Open `train_colab.ipynb` in Colab, select **Runtime → Change runtime type → T4 GPU**, replace `YOUR_USERNAME` in the first cell with your GitHub username, and run the cells in order.

## 8. Step-by-Step Usage

### Step 1: Pre-label the images

```bash
python scripts/01_prelabel.py
```

Options: `--images` (input folder), `--out` (label folder), `--model` (default `yolov8x.pt`), `--conf` (confidence threshold, default 0.30).

Output: one `.txt` label file per image in `dataset_raw_labels/`, plus `classes.txt`.

**Review the labels manually.** Open labelImg, set *Open Dir* to `dataset_raw_images`, set *Change Save Dir* to `dataset_raw_labels`, switch the format to **YOLO**, and correct every image. The pre-labels are only a starting point.

### Step 2: Split the dataset

```bash
python scripts/02_split_dataset.py
python scripts/00_dataset_stats.py
```

Output: the `dataset/` folder in YOLO layout, and `results/dataset_stats.csv` with the class distribution per split.

### Step 3: Train and compare the models

```bash
wandb login
python scripts/03_train_compare.py --epochs 60 --batch 16
```

For each of `yolov8s`, `yolov8m` and `yolov8l` the script:

1. fine-tunes the COCO-pretrained weights on the training split and validates on the validation split after every epoch,
2. loads the best checkpoint (`best.pt`) and evaluates it on the **held-out test split**,
3. records precision, recall, mAP@0.5, mAP@0.5:0.95, per-class AP@0.5, parameter count, inference time and training time,
4. runs predictions on the test images and saves the annotated results,
5. logs everything to Weights & Biases.

Finally it writes `results/comparison.csv`. Useful options: `--models`, `--epochs`, `--imgsz`, `--batch`, `--patience`, `--wandb_project`, `--no_wandb`.

### Step 4: Generate the PDF report

Write your analysis in `report_notes.md` (paragraphs separated by blank lines), then run:

```bash
python scripts/04_make_report.py \
  --github_url https://github.com/<USERNAME>/vehicle-yolo \
  --wandb_url <WANDB_PROJECT_URL>
```

The generated `report.pdf` contains the workflow description, dataset statistics, comparison tables, training and validation curves, confusion matrices, sample predictions and your discussion.

## 9. Training Configuration

| Parameter | Value | Reason |
|-----------|-------|--------|
| Models | YOLOv8s / YOLOv8m / YOLOv8l | Required comparison of small, medium and large |
| Initial weights | COCO pretrained | Transfer learning for a tiny dataset |
| Epochs | 60 (adjustable) | Enough for convergence on a small dataset |
| Image size | 640 | Standard YOLOv8 input size |
| Batch size | 16 on Colab (script default 8) | Lower it if the GPU runs out of memory |
| Early stopping patience | 20 epochs | Stops when validation fitness stops improving |
| Seed | 0 | Reproducibility |
| Augmentation | Ultralytics defaults (mosaic, flip, HSV, scale) | Reduces over-fitting on a small dataset |
| Split | 70 / 20 / 10 | Standard split |

If you change any of these values, mention it in your report so the comparison stays transparent.

## 10. Evaluation Metrics Explained

- **IoU (Intersection over Union):** overlap between a predicted box and a ground-truth box divided by their union. A prediction counts as correct when IoU exceeds a threshold.
- **Precision:** of all boxes the model predicted, the fraction that were correct. High precision means few false alarms.
- **Recall:** of all real vehicles, the fraction the model found. High recall means few missed vehicles.
- **AP (Average Precision):** area under the precision-recall curve for one class.
- **mAP@0.5:** mean AP over all classes with an IoU threshold of 0.5 (lenient localization).
- **mAP@0.5:0.95:** mean AP averaged over IoU thresholds from 0.5 to 0.95 in steps of 0.05 (strict localization). This is the primary metric used to rank the models.
- **Box / class / DFL loss:** the three components of the YOLOv8 training loss (box regression, classification and distribution focal loss). Lower is better; a growing gap between training and validation loss indicates over-fitting.
- **Inference time:** milliseconds per image on the evaluation hardware.

## 11. Where to Find the Results

Results are not hard-coded in this README. They are produced by running the pipeline and appear in the following places:

| What | Where |
|------|-------|
| Class distribution per split | `results/dataset_stats.csv` |
| Test-set comparison of the three models (precision, recall, mAP, per-class AP, parameters, speed, training time) | `results/comparison.csv` |
| Training and validation loss curves, precision / recall / mAP curves | `results/train_loss.png`, `results/val_loss.png`, `results/val_metrics.png` |
| Bar chart comparing the models on the test split | `results/test_bar.png` |
| Confusion matrices, PR curves and F1 curves | `runs/<model>_test/` |
| Annotated predictions on test images | `runs/<model>_pred/` |
| Live curves for every run | Weights & Biases project (see next section) |
| Complete summary with figures and discussion | `report.pdf` |

## 12. Experiment Tracking with Weights & Biases

Per-epoch training and validation losses, precision, recall and mAP for all three models are logged to Weights & Biases, together with a final comparison table.

**Project link:** `<add your wandb project link here after training>`

To use it, create a free account, run `wandb login` and paste your API key. To train without wandb, pass `--no_wandb` to `03_train_compare.py`.

## 13. Running Inference

Weight files are not stored in this repository because of their size. After training, the best checkpoint of each model is saved at `runs/<model>/weights/best.pt`.

```python
from ultralytics import YOLO

model = YOLO("runs/yolov8m/weights/best.pt")
results = model.predict("path/to/image.jpg", conf=0.25, save=True)
```

Or from the command line:

```bash
yolo predict model=runs/yolov8m/weights/best.pt source=path/to/image_or_folder conf=0.25
```

## 14. Reproducibility

- The dataset split uses a fixed seed (`--seed 42`) and the training script uses `seed=0`.
- Package versions can differ between machines. For strict reproducibility, run `pip freeze > requirements-lock.txt` after a successful run and commit the file.
- GPU training can be slightly non-deterministic, so small metric differences between runs are expected.

## 15. Troubleshooting

| Problem | Solution |
|---------|----------|
| `CUDA out of memory` | Lower `--batch` (for example 8 or 4) or `--imgsz` (for example 512). |
| Very low AP for Bus / Truck / Bicycle / Motorcycle | These classes have few examples. Check the labels and add more data (see section 5.5). |
| `FileNotFoundError: dataset/images/test` | Run `scripts/02_split_dataset.py` before training. |
| wandb asks for a login | Run `wandb login`, or pass `--no_wandb`. |
| No pre-label boxes created | Lower `--conf` in `01_prelabel.py` (for example 0.15), especially for night images. |
| Report script cannot find results | Run `03_train_compare.py` first so that `results/comparison.csv` and `runs/` exist. |
| Training is too slow | Use a GPU runtime, or reduce `--epochs` and `--batch`. |

## 16. Limitations

- **Small dataset.** With only 100 images, the test split contains very few images, so test metrics have a wide margin of error and should be interpreted with care.
- **Class imbalance.** Cars dominate; AP for the rare classes can swing strongly with a single image.
- **Hard conditions.** Night scenes, glare, occlusion and distant vehicles are difficult and likely produce most errors.
- **Limited domain.** The images come from a limited set of cameras and locations, so generalization to other countries, camera angles or weather is untested.

## 17. Future Work

- Collect and label more data, especially buses, trucks, bicycles and motorcycles.
- Apply class-balancing strategies and stronger augmentation (brightness and night-time augmentation).
- Try a larger input size for distant vehicles.
- Use k-fold cross-validation to get more reliable metrics on a small dataset.
- Compare with newer YOLO versions and add multi-object tracking for vehicle counting.

## 18. Assignment Requirements and Where They Are Covered

| Requirement | Where it is covered |
|-------------|---------------------|
| Label the dataset with a labeling tool and split it into train / validation / test | Sections 5.2 and 5.4, `scripts/01_prelabel.py`, `scripts/02_split_dataset.py` |
| Five classes: Car, Bicycle, Bus, Truck, Motorcycle | `classes.txt`, `data.yaml` |
| Use YOLOv5 or YOLOv8 | Ultralytics YOLOv8 (`scripts/03_train_compare.py`) |
| Compare small, medium and large models | `scripts/03_train_compare.py`, `results/comparison.csv` |
| Accuracy and loss report with wandb or Comet | Section 12 |
| PDF report with workflow, output images, accuracy and loss | `scripts/04_make_report.py`, `report.pdf` |
| Project on GitHub | This repository |

## 19. References

- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
- Weights & Biases: https://wandb.ai
- labelImg: https://github.com/HumanSignal/labelImg
- Lin et al., *Microsoft COCO: Common Objects in Context*, 2014
