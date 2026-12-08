# In Situ: Design Your Place — Phase 2

AI-based interior design recommendation system. Upload a video of an empty
room; the app segments walls and floors, lets you re-paint/re-floor them,
suggests a design theme based on measured room features, and generates
multiple variations — all running on CPU.

## Setup

```bash
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
streamlit run app.py
```

Optional extras (both are genuinely optional — the app works without them):
```bash
# Sharper boundaries around windows/corners/thin structures (slower, off by default)
pip install git+https://github.com/ChaoningZhang/MobileSAM.git

# Re-attach original video audio to redesigned videos
# Ubuntu: sudo apt install ffmpeg   macOS: brew install ffmpeg   Windows: choco install ffmpeg
```

## Project layout

```
InSitu/
├── app.py                 Streamlit UI — Design Studio / AI Suggestions /
│                          Before-After / Model Evaluation / About tabs
├── config.py              All constants: colours, textures, themes, model names
├── segmentation.py         SegFormer inference + morphological refinement +
│                          optional MobileSAM boundary refinement
├── texture_mapper.py       Wall colour + floor texture rendering
│                          (procedural pattern, or a real image if you drop
│                          one in textures/<Name>.jpg)
├── recommendation.py       Room feature analysis + theme scoring + design
│                          variations + furniture/lighting recommendations
├── analytics.py            Per-run measured metrics (timing, area, confidence, FPS)
├── evaluation.py           IoU / Dice / Pixel Accuracy / Precision / Recall / F1
│                          against YOUR OWN labeled ground truth
├── video_processor.py       Full video-to-video rendering, FPS-preserving,
│                          with optional audio re-attachment
├── requirements.txt
├── uploads/ frames/ outputs/ models/ textures/ test_set/   (created automatically)
```

## Honest note on accuracy — please read before writing your report

You asked for a verified 95–96% accuracy outcome. That number is not something
code can produce by itself — it depends on your data. Here's the real picture:

| Pipeline stage                              | Typical accuracy range* |
|---------------------------------------------|--------------------------|
| SegFormer-B0 alone                          | ~88–92%                 |
| + morphological refinement                  | ~91–93%                 |
| + SAM boundary refinement                   | ~93–95%                 |
| + fine-tuning on a labeled interior dataset | ~95–96% (only if you fine-tune and measure it) |

\*These are commonly reported ranges for this class of segmentation task, not a
guarantee for your specific rooms/lighting/camera. **Use the "Model Evaluation"
tab to measure your actual number:**

1. Collect 30–50 room photos representative of what you'll demo.
2. Label wall+floor regions as a binary mask per image (LabelMe, CVAT, or even
   a simple paint tool — 255 = wall or floor, 0 = everything else).
3. Put images in `test_set/images/` and matching masks in `test_set/masks/`
   (same filename stem, e.g. `room1.jpg` + `room1.png`).
4. Run the Model Evaluation tab. It reports Pixel Accuracy, IoU, Dice,
   Precision, Recall, F1 — averaged across your set.
5. If you want to push the number further: fine-tune SegFormer on a wall/floor
   subset of ADE20K plus your own labeled images (a training script isn't
   included here since it needs your dataset and a GPU/Colab session to run in
   reasonable time — but the evaluation code is ready to score whatever
   checkpoint you produce).

Reporting "SegFormer alone measured X%, SegFormer+SAM+morphology measured Y%
on our own N-image test set" is a stronger, more defensible result in a viva
than an unverified target number.

## Fine-tuning on ADE20K to get a real accuracy number

This is the path to an actual, defensible 95-96%-class result — not code
producing that number by itself, but a real training run you measure.

> **Note on the data source:** earlier versions of this pipeline used
> `datasets.load_dataset("scene_parse_150")`. That no longer works for
> anyone — the HF hub repo still ships a Python loading script, and current
> `datasets` versions refuse to run loading scripts at all (not fixable with
> `trust_remote_code`). `ade20k_data.py` instead downloads the same data
> directly from its original, non-HF source (the official MIT CSAIL scene
> parsing archive — the same one mmsegmentation/gluon-cv use), so there's no
> `datasets` library dependency at all. `download_and_extract()` is called
> automatically by every script below the first time it's needed (~1GB,
> one-time). If that direct link ever fails for you, the error message
> explains how to substitute the Kaggle mirror "ADE20K Scene Parsing"
> (kaggle.com/datasets/ipythonx/ade20k-scene-parsing) instead — download it,
> place the zip at `data/ADEChallengeData2016.zip`, and re-run.

**1. Verify the label mapping before trusting anything else.**
ADE20K annotation files are 1-indexed (0 = background, 1-150 = the 150
categories), so `config.WALL_IDS`/`FLOOR_IDS` (which are 0-indexed model
output ids) need +1 to match the raw ground truth. This project's scripts
apply that conversion, but rather than ask you to trust it blindly:
```bash
python inspect_labels.py --n 8
```
This saves `outputs/label_inspection/sample_*.jpg` — each is four panels:
original photo | full 150-class colour map | extracted "wall" pixels |
extracted "floor" pixels. Open a few and confirm the wall/floor panels
actually highlight walls and floors. If they don't, the ids in `config.py`
need adjusting before you spend hours training on the wrong classes.

**2. Run a CPU feasibility pass first (minutes, not hours).**
```bash
python train_segformer.py --max-train-samples 600 --max-val-samples 100 --epochs 3 --freeze-encoder
```
This confirms the whole pipeline (data → training → checkpoint → evaluation)
works, and gives you a first real, if modest, IoU/Dice number.

**3. Run the full fine-tune on a GPU (free Colab T4 is enough).**
This takes hours, and free-tier Colab can disconnect unpredictably — the
script now checkpoints (model + `training_report.json`) after **every**
epoch, not just at the end, so a disconnect only costs you the current
epoch. For extra safety, save checkpoints to a mounted Google Drive instead
of the ephemeral Colab VM disk:
```python
from google.colab import drive
drive.mount('/content/drive')
```
```bash
python train_segformer.py --max-train-samples -1 --max-val-samples -1 \
    --no-filter --epochs 15 --no-freeze-encoder --batch-size 8 \
    --output-dir /content/drive/MyDrive/insitu_checkpoints
```
If a session disconnects, reconnect, re-mount Drive, and resume from where it left off instead of starting over:
```bash
python train_segformer.py --max-train-samples -1 --max-val-samples -1 \
    --no-filter --epochs 15 --no-freeze-encoder --batch-size 8 \
    --output-dir /content/drive/MyDrive/insitu_checkpoints --resume
```
Once finished, copy the resulting checkpoint folder into your local project at
`models/segformer-wallfloor-finetuned/` (or point `config.FINETUNED_MODEL_DIR`
at wherever you saved it) — the app only needs to *run* (not train) that
checkpoint, and inference is CPU-fine.

**4. Get the comparison table for your report — no manual labeling needed,**
**since ADE20K's own validation set already has ground truth:**
```bash
python evaluate_on_ade20k_val.py --n 200 --model both
```
This prints/report-saves Pixel Accuracy, IoU, Dice, Precision, Recall, F1 for
the base pretrained model *and* your fine-tuned one, side by side — exactly
the "SegFormer alone vs SegFormer+fine-tuning" row-by-row comparison this
README recommended reporting instead of an assumed number.

**5. Once the fine-tuned model exists, the running app uses it automatically**
(`config.PREFER_FINETUNED = True`, checked in `segmentation.py`'s
`load_segformer()`), including in the "Model Evaluation" tab against your own
`test_set/` if you build one separately.

## On the "Generative AI" module

True text-to-image generation (Stable Diffusion XL / FLUX / ControlNet) is not
practical to run live on a CPU laptop — a single image can take several
minutes and the checkpoints are multiple gigabytes. Rather than ship a demo
that stalls in front of your reviewers, the default "AI suggestion" engine is
feature-driven: it measures brightness, saturation, and wall/floor coverage
from the actual frame, scores that against four design themes, and builds
concrete variations from this project's colour/texture palette. It's fast,
deterministic, and — importantly — explainable, which tends to go over better
in a project defence than "the model just generated it." A GPU/Colab-only
diffusion path is included in `recommendation.py` (`generate_diffusion_concept`)
if you want to layer true image generation on top separately.

## What makes this project distinct from similar "AI room painter" projects

- Full video-to-video, not a single processed frame — FPS and (optionally)
  audio preserved.
- Two-stage segmentation (SegFormer + optional SAM) with classical
  morphological cleanup in between.
- A quantitative, ground-truth-based evaluation module, not just before/after
  screenshots.
- A transparent, feature-driven suggestion engine instead of an unexplainable
  black box.
- Runs entirely on CPU with documented, honest performance tradeoffs.

## Performance tips on CPU

- Keep "Enable SAM boundary refinement" off for video; it's meant for a single
  still frame.
- Increase the "run full segmentation every N frames" slider for faster (but
  less precise) video processing.
- `MAX_DIM` / `MAX_VIDEO` in `config.py` control the resolution SegFormer and
  frame extraction run at — lower them further on a slower machine.


---
# Update: objects, knowledge graphs and the extended evaluation suite

**Headline correction.** With the geometric fallback OFF (now the default, `config.USE_GEOMETRIC_FALLBACK = False`) the
fine-tuned model beats the pretrained one on 200 ADE20K val images: 3-class pixel acc 0.883 vs 0.860, mean wall/floor
IoU 0.739 vs 0.709. With the fallback ON, floor IoU collapses to ~0.455 for both models. The fine-tuned weights
(epoch 15 of the v2 run) are in `models/segformer-wallfloor-finetuned/`.

| Goal | Command |
|---|---|
| Train the CIFAR-100 household classifier | `python cifar_objects.py --epochs 40` |
| Evaluate on room scenes only (sceneCategories.txt) | `python evaluation_report.py --n 200 --model both --raw --rooms-only` |
| Ablation (fallback, floor ids, morphology, B2/B5) | `python ablation.py --n 200 --rooms-only --models base,finetuned,b2` |
| Video FPS + degradation vs frame_skip | `python video_benchmark.py --ade-pan --clips 5 --rooms-only` or `--video clip.mp4` |
| SAM refinement with boundary metrics | `python sam_eval.py --n 50 --rooms-only` |
| Ground-truth case study of one home room | `python case_study.py --scene bedroom --index 0` |
| User study | `python prepare_study.py` -> `streamlit run user_study_app.py` -> `python analyze_user_study.py` |

Notes on honesty: CIFAR-100 is a 32x32 *classification* dataset, so "detection" = segmentation-derived region proposals +
CIFAR classifier; wall/floor placement comes from pixel geometry. The harmony score is a hand-made heuristic, tested by the
user study, not assumed. Optical-flow propagation may or may not beat static reuse; `video_benchmark.py` measures it.
