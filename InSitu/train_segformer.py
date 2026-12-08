"""
train_segformer.py — fine-tune SegFormer on ADE20K for wall/floor segmentation

Reads the ADE20K / MIT Scene Parsing benchmark via ade20k_data.py, which
downloads the official archive directly (see that module's docstring for
why — the HF hub loading-script path is permanently broken as of this
writing).

WHAT THIS DOES
  1. Loads ADE20K train/validation splits.
  2. Remaps the original 150-class annotation to a 3-class problem this
     project actually needs: 0=other, 1=wall, 2=floor.
  3. Replaces SegFormer's 150-class head with a 3-class head
     (`ignore_mismatched_sizes=True`), keeping the pretrained backbone.
  4. Fine-tunes (encoder frozen by default — see --freeze-encoder) and
     evaluates IoU/Dice/Pixel-Accuracy/Precision/Recall/F1 every epoch using
     the SAME metric functions the app's Model Evaluation tab uses
     (evaluation.py), so the numbers you get here are directly comparable/
     reportable.
  5. Saves TWO checkpoints: the latest epoch to --output-dir (for resuming
     an interrupted run) and, separately, whichever epoch had the best mean
     wall+floor validation IoU so far to `<output-dir>_best`. Use the
     `_best` folder for deployment. This distinction matters: in an earlier
     run of this project, validation IoU peaked at epoch 9 of 15 and then
     drifted slightly worse for the rest of training — saving only the
     final epoch would have kept the worse checkpoint.

HARDWARE REALITY — PLEASE READ
  Fine-tuning a transformer encoder on thousands of images is not a CPU-
  laptop task in any reasonable timeframe. This script defaults to a
  CPU-feasible "smoke test" configuration (frozen encoder, small subset,
  few epochs) so you can confirm the whole pipeline works end-to-end and
  get a first real number. For a real result, run this on a GPU (a free
  Colab T4 is enough): unfreeze the encoder, use the full training split,
  and train for more epochs. Only the (cheap) inference step needs to run
  on your CPU app afterward — the fine-tuned checkpoint loads and runs on
  CPU just like the base model.

  A lower learning rate than the default is recommended once you unfreeze
  the encoder (e.g. --lr 2e-5 instead of the 5e-5 default, which is sized
  for decode-head-only training) — fully unfreezing a pretrained
  transformer encoder with a learning rate tuned for training a small head
  alone is a plausible contributor to the overfitting/drift described
  above.

USAGE (CPU feasibility run, ~600 train / ~100 val images, frozen encoder):
    python train_segformer.py --max-train-samples 600 --max-val-samples 100 \
        --epochs 3 --freeze-encoder

USAGE (full run — GPU/Colab recommended):
    python train_segformer.py --max-train-samples -1 --max-val-samples -1 \
        --no-filter --epochs 15 --no-freeze-encoder --batch-size 8 --lr 2e-5
"""

import argparse
import json
import os
import time

import numpy as np

import config as cfg
import evaluation as ev

# Raw ADE20K annotation ids are model-class-id + 1 (0 = background). See
# inspect_labels.py — run that first to confirm this before trusting results.
WALL_RAW_IDS = {i + 1 for i in cfg.WALL_IDS}
FLOOR_RAW_IDS = {i + 1 for i in cfg.FLOOR_IDS}

NUM_LABELS = 3  # 0=other, 1=wall, 2=floor
ID2LABEL = {0: "other", 1: "wall", 2: "floor"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def remap_annotation(raw_label_arr):
    """150-class (1-indexed, 0=bg) ADE20K annotation -> 3-class 0/1/2 array."""
    out = np.zeros_like(raw_label_arr, dtype=np.int64)
    out[np.isin(raw_label_arr, list(WALL_RAW_IDS))] = 1
    out[np.isin(raw_label_arr, list(FLOOR_RAW_IDS))] = 2
    return out


def build_dataset(split, max_samples, filter_relevant, min_relevant_frac=0.03):
    """Loads an ADE20K split and optionally filters down to images that
    actually contain wall/floor pixels above `min_relevant_frac` — this
    concentrates a small CPU-feasible sample on relevant supervision.
    Set filter_relevant=False for a full/GPU run (keeps class diversity)."""
    import ade20k_data
    ade20k_data.download_and_extract()
    ds = ade20k_data.load_split(split)

    if not filter_relevant and (max_samples is None or max_samples < 0):
        return ds

    kept_indices = []
    for i in range(len(ds)):
        if max_samples is not None and 0 <= max_samples <= len(kept_indices):
            break
        if not filter_relevant:
            kept_indices.append(i)
            continue
        raw = np.array(ds[i]["annotation"])
        relevant_frac = (np.isin(raw, list(WALL_RAW_IDS | FLOOR_RAW_IDS))).mean()
        if relevant_frac >= min_relevant_frac:
            kept_indices.append(i)

    return ds.select(kept_indices)


class WallFloorDataset:
    """torch Dataset wrapper — kept as a plain class with lazy torch import
    so this file can be inspected/partially tested without torch installed."""

    def __init__(self, hf_dataset, processor, image_size):
        self.ds = hf_dataset
        self.processor = processor
        self.image_size = image_size

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        image = sample["image"].convert("RGB")
        raw_label = np.array(sample["annotation"])
        label_3class = remap_annotation(raw_label)

        encoded = self.processor(
            images=image,
            segmentation_maps=label_3class,
            return_tensors="pt",
            do_reduce_labels=False,
        )
        return {
            "pixel_values": encoded["pixel_values"][0],
            "labels": encoded["labels"][0],
        }


def build_model(freeze_encoder):
    from transformers import SegformerForSemanticSegmentation
    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg.SEGFORMER_MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    if freeze_encoder:
        # Freeze everything except the decode head (which includes the new
        # 3-class classifier). Matched by parameter name prefix rather than
        # `model.segformer.encoder` directly: transformers has reorganised
        # SegFormer's internal submodule layout across versions (the
        # `segformer`/`decode_head` top-level split is what stays stable,
        # confirmed against the current SegformerForSemanticSegmentation
        # constructor), so name-prefix matching survives those refactors.
        frozen, trainable = 0, 0
        for name, p in model.named_parameters():
            if name.startswith("decode_head"):
                trainable += p.numel()
            else:
                p.requires_grad = False
                frozen += p.numel()
        print(f"Encoder frozen: {frozen:,} params frozen, {trainable:,} params trainable (decode head only)")
    return model


def evaluate_model(model, processor, val_ds, device, max_batches=None):
    import torch
    model.eval()
    per_image = {"wall": [], "floor": []}

    with torch.no_grad():
        for i in range(len(val_ds)):
            if max_batches is not None and i >= max_batches:
                break
            item = val_ds[i]
            pixel_values = item["pixel_values"].unsqueeze(0).to(device)
            labels = item["labels"].numpy()

            outputs = model(pixel_values=pixel_values)
            logits = torch.nn.functional.interpolate(
                outputs.logits, size=labels.shape, mode="bilinear", align_corners=False
            )
            pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()

            for cls_id, cls_name in ((1, "wall"), (2, "floor")):
                pred_mask = (pred == cls_id).astype(np.uint8) * 255
                gt_mask = (labels == cls_id).astype(np.uint8) * 255
                per_image[cls_name].append(ev.evaluate_pair(pred_mask, gt_mask))

    averages = {}
    for cls_name, results in per_image.items():
        if not results:
            continue
        keys = results[0].keys()
        averages[cls_name] = {k: float(np.mean([r[k] for r in results])) for k in keys}
    return averages


def main(args):
    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(cfg.CPU_THREADS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("No GPU detected — using the CPU-feasibility defaults. For a full "
              "training run, use a GPU/Colab session (see this file's docstring).")

    output_dir = args.output_dir or cfg.FINETUNED_MODEL_DIR
    os.makedirs(output_dir, exist_ok=True)

    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    processor = SegformerImageProcessor.from_pretrained(cfg.SEGFORMER_MODEL_NAME)

    print("Loading ADE20K train split...")
    train_hf = build_dataset("train", args.max_train_samples, filter_relevant=not args.no_filter)
    print(f"Train samples: {len(train_hf)}")

    print("Loading ADE20K validation split...")
    val_hf = build_dataset("validation", args.max_val_samples, filter_relevant=not args.no_filter)
    print(f"Validation samples: {len(val_hf)}")

    train_ds = WallFloorDataset(train_hf, processor, args.image_size)
    val_ds = WallFloorDataset(val_hf, processor, args.image_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # Resume from a previous (possibly interrupted) run if requested and present —
    # this is what makes a multi-hour Colab session survivable across disconnects.
    start_epoch = 0
    history = []
    history_path = os.path.join(output_dir, "training_report.json")
    if args.resume and os.path.isdir(output_dir) and \
            os.path.exists(os.path.join(output_dir, "config.json")):
        print(f"Resuming from checkpoint at {output_dir}")
        model = SegformerForSemanticSegmentation.from_pretrained(output_dir).to(device)
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)
            start_epoch = len(history)
            print(f"Resuming at epoch {start_epoch + 1} ({start_epoch} already completed)")
    else:
        model = build_model(freeze_encoder=args.freeze_encoder).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr)

    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,} "
          f"(encoder {'frozen' if args.freeze_encoder else 'trainable'})")
    print(f"Checkpointing to {output_dir} after every epoch — safe to interrupt and "
          f"resume later with --resume --output-dir {output_dir}")

    best_dir = output_dir.rstrip("/\\") + "_best"
    os.makedirs(best_dir, exist_ok=True)
    best_mean_iou = -1.0
    best_epoch = None
    # If resuming, recover the best-so-far from history rather than resetting to -1,
    # so a later worse epoch after resume still can't overwrite an earlier better one.
    if history:
        for e in history:
            miou = (e["val_metrics"]["wall"]["iou"] + e["val_metrics"]["floor"]["iou"]) / 2
            if miou > best_mean_iou:
                best_mean_iou = miou
                best_epoch = e["epoch"]
    print(f"Best checkpoint (by mean wall+floor IoU) will be kept separately at {best_dir} "
          f"— use THAT folder for deployment, not just the final epoch, since validation "
          f"performance can peak before training finishes and drift afterward.")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        avg_loss = running_loss / max(n_batches, 1)
        epoch_time = time.time() - t0

        val_metrics = evaluate_model(model, processor, val_ds, device,
                                      max_batches=args.max_val_batches_per_eval)

        print(f"Epoch {epoch + 1}/{args.epochs} — loss {avg_loss:.4f} — {epoch_time:.1f}s")
        for cls_name, m in val_metrics.items():
            print(f"    {cls_name:5s}: IoU {m['iou']:.3f}  Dice {m['dice']:.3f}  "
                  f"PixelAcc {m['pixel_accuracy']:.3f}  P {m['precision']:.3f}  "
                  f"R {m['recall']:.3f}  F1 {m['f1']:.3f}")

        history.append({"epoch": epoch + 1, "train_loss": avg_loss,
                         "epoch_time_s": epoch_time, "val_metrics": val_metrics})

        mean_iou = (val_metrics["wall"]["iou"] + val_metrics["floor"]["iou"]) / 2
        if mean_iou > best_mean_iou:
            best_mean_iou = mean_iou
            best_epoch = epoch + 1
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            with open(os.path.join(best_dir, "training_report.json"), "w") as f:
                json.dump({"best_epoch": best_epoch, "best_mean_iou": best_mean_iou,
                            "val_metrics": val_metrics}, f, indent=2)
            print(f"    (new best: mean IoU {mean_iou:.3f} — saved to {best_dir})")

        # Save after EVERY epoch, not just at the end — a multi-hour Colab run
        # can disconnect at any point, and this way you only lose the current
        # epoch's progress, not the whole run.
        model.save_pretrained(output_dir)
        processor.save_pretrained(output_dir)
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)
        print(f"    (checkpoint saved to {output_dir})")

    print(f"\nFinal epoch's checkpoint saved to {output_dir} (for --resume purposes).")
    print(f"BEST checkpoint (epoch {best_epoch}, mean IoU {best_mean_iou:.3f}) saved separately to {best_dir}.")
    print(f"Use {best_dir} for deployment — copy ITS contents into "
          f"{cfg.FINETUNED_MODEL_DIR} (or set config.FINETUNED_MODEL_DIR to it directly), "
          f"not the final-epoch folder, since validation performance can peak mid-run and "
          f"drift afterward (this happened in an earlier run of this project).")
    print("Report the BEST epoch's val_metrics in your project report — that is a "
          "real, measured number, not an assumed one.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-train-samples", type=int, default=600,
                         help="-1 for the full ~20k train split (GPU recommended)")
    parser.add_argument("--max-val-samples", type=int, default=100,
                         help="-1 for the full ~2k validation split")
    parser.add_argument("--max-val-batches-per-eval", type=int, default=100,
                         help="Cap per-epoch validation cost; final epoch still capped by --max-val-samples")
    parser.add_argument("--no-filter", action="store_true",
                         help="Disable filtering to wall/floor-relevant images (recommended for a full/GPU run)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--output-dir", type=str, default=None,
                         help="Where to save checkpoints (default: config.FINETUNED_MODEL_DIR). "
                              "Point this at a mounted Google Drive path for a long Colab run, "
                              "e.g. /content/drive/MyDrive/insitu_checkpoints")
    parser.add_argument("--resume", action="store_true",
                         help="Resume training from --output-dir if a checkpoint + training_report.json exist there")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--freeze-encoder", dest="freeze_encoder", action="store_true", default=True)
    parser.add_argument("--no-freeze-encoder", dest="freeze_encoder", action="store_false")
    args = parser.parse_args()
    main(args)
