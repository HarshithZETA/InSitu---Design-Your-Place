# Colab steps (GPU runtime). Each block = one cell.

```python
from google.colab import drive; drive.mount('/content/drive')
```
```bash
cd /content && rm -rf InSitu && unzip -q /content/drive/MyDrive/InSitu_v3.zip -d /content && cd /content/InSitu
pip -q install -r requirements.txt
```
```bash
# 1. CIFAR-100 household classifier  (~3-6 min on a T4)
python cifar_objects.py --epochs 40
```
```bash
# 2. room-scene evaluation + ablation (downloads ADE20K ~1 GB on first use)
python evaluation_report.py --n 200 --model both --raw --rooms-only --out outputs/report_rooms
python ablation.py --n 200 --rooms-only --models base,finetuned,b2
```
```bash
# 3. video + SAM
python video_benchmark.py --ade-pan --clips 5 --rooms-only
pip -q install git+https://github.com/ChaoningZhang/MobileSAM.git timm
python -c "import segmentation as s; s.download_mobile_sam_checkpoint()"
python sam_eval.py --n 50 --rooms-only
```
```bash
# 4. ground-truth case study (a home bedroom, then a living room)
python case_study.py --scene bedroom --index 0 --tag bedroom0
python case_study.py --scene living_room --index 0 --tag living0
```
```bash
# 5. copy everything back
cd /content/InSitu && zip -qr /content/drive/MyDrive/insitu_results_v3.zip outputs models/cifar_household.pt
```
