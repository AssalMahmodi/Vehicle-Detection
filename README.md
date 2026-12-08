# تشخیص وسایل نقلیه با YOLOv8 (تمرین ۵ یادگیری عمیق)

Fine-tuning مدل‌های YOLOv8 (small / medium / large) برای تشخیص ۵ کلاس:
`Car, Bicycle, Bus, Truck, Motorcycle`

## ساختار مخزن
```
dataset_raw_images/   ۱۰۰ تصویر دوربین ترافیکی (همه به jpg تبدیل شده‌اند)
dataset_raw_labels/   برچسب‌ها (فرمت YOLO)  <- بعد از مرحله ۱ و اصلاح دستی
dataset/              خروجی تقسیم train/val/test
scripts/              مراحل پروژه
data.yaml  classes.txt  train_colab.ipynb  report_notes.md
```

## مراحل اجرا
```bash
pip install -r requirements.txt

# 1) پیش‌برچسب‌گذاری با مدل COCO و سپس اصلاح دستی (مرحله ضروری)
python scripts/01_prelabel.py
#    labelImg را باز کنید: Open Dir = dataset_raw_images ، Change Save Dir = dataset_raw_labels
#    فرمت را روی YOLO بگذارید، جعبه‌های اشتباه را اصلاح و جعبه‌های جاافتاده را اضافه کنید.

# 2) تقسیم دیتاست (۷۰/۲۰/۱۰) و آمار
python scripts/02_split_dataset.py
python scripts/00_dataset_stats.py

# 3) آموزش سه مدل s / m / l + ثبت در wandb + ارزیابی روی test
wandb login
python scripts/03_train_compare.py --epochs 60 --batch 16

# 4) گزارش PDF (متن تحلیل را در report_notes.md بنویسید)
python scripts/04_make_report.py --github_url <لینک گیت‌هاب> --wandb_url <لینک wandb>
```
آموزش به GPU نیاز دارد؛ نوت‌بوک `train_colab.ipynb` را در Google Colab اجرا کنید.

## نتایج
جدول مقایسه در `results/comparison.csv` و گزارش کامل در `report.pdf` قرار می‌گیرد.
