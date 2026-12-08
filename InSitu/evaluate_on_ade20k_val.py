"""
evaluate_on_ade20k_val.py

Evaluates wall/floor segmentation accuracy directly against ADE20K's own
validation split ground truth — no manual labeling needed. This produces
the "before vs after fine-tuning" comparison table the README recommends
for your project report.

Usage:
    python evaluate_on_ade20k_val.py --n 200
    python evaluate_on_ade20k_val.py --n 200 --model base
    python evaluate_on_ade20k_val.py --n 200 --model finetuned
"""

import argparse
import json
import os

import numpy as np
import cv2

import config as cfg
import evaluation as ev
import segmentation as seg
from train_segformer import remap_annotation, WALL_RAW_IDS, FLOOR_RAW_IDS


def _load_ade20k_val(n, min_relevant_frac, no_filter, rooms_only=False, scenes=None):
    """Loads the ADE20K validation split and, by default, filters down to
    images that actually contain a meaningful proportion of wall/floor
    ground truth. ADE20K is a general scene-parsing dataset (streets,
    landscapes, animals, etc.) — evaluating an indoor wall/floor model on
    unfiltered images means many samples have no wall/floor to find at all,
    which drowns out real model differences under this project's geometric
    fallback (see segmentation.py) rather than measuring segmentation
    quality. Use --no-filter to reproduce the old (unfiltered) behaviour."""
    import ade20k_data
    ade20k_data.download_and_extract()
    ds = ade20k_data.load_split("validation")
    if rooms_only or scenes:
        ds, counts = ade20k_data.select_scenes(ds, scenes)
        print(f"Room-scene filter: {len(ds)} images -> {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}")

    if no_filter:
        if n is not None and n > 0:
            ds = ds.select(range(min(n, len(ds))))
        return ds

    kept = []
    for i in range(len(ds)):
        if n is not None and 0 <= n <= len(kept):
            break
        raw = np.array(ds[i]["annotation"])
        relevant_frac = np.isin(raw, list(WALL_RAW_IDS | FLOOR_RAW_IDS)).mean()
        if relevant_frac >= min_relevant_frac:
            kept.append(i)

    if not kept:
        raise RuntimeError(
            f"No validation images met the min_relevant_frac={min_relevant_frac} threshold — "
            "lower --min-relevant-frac or use --no-filter."
        )
    return ds.select(kept)


def evaluate_checkpoint(model_source, ds):
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    processor = SegformerImageProcessor.from_pretrained(model_source)
    model = SegformerForSemanticSegmentation.from_pretrained(model_source)
    model.eval()

    wall_results, floor_results = [], []
    wall_fallbacks = floor_fallbacks = 0

    for i in range(len(ds)):
        sample = ds[i]
        image_rgb = np.array(sample["image"].convert("RGB"))
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        raw_label = np.array(sample["annotation"])
        gt_3class = remap_annotation(raw_label)

        wall_mask, floor_mask, meta = seg.get_segformer_masks(image_bgr, processor, model)
        wall_fallbacks += int(meta.get("wall_fallback", False))
        floor_fallbacks += int(meta.get("floor_fallback", False))

        gt_wall = (gt_3class == 1).astype(np.uint8) * 255
        gt_floor = (gt_3class == 2).astype(np.uint8) * 255

        wall_results.append(ev.evaluate_pair(wall_mask, gt_wall))
        floor_results.append(ev.evaluate_pair(floor_mask, gt_floor))

    def _avg(results):
        keys = results[0].keys()
        return {k: float(np.mean([r[k] for r in results])) for k in keys}

    n = len(ds)
    return {
        "wall": _avg(wall_results), "floor": _avg(floor_results), "n": n,
        "wall_fallback_rate": wall_fallbacks / n, "floor_fallback_rate": floor_fallbacks / n,
    }


def main(args):
    ds = _load_ade20k_val(args.n, args.min_relevant_frac, args.no_filter, rooms_only=args.rooms_only)
    print(f"Evaluating on {len(ds)} ADE20K validation images "
          f"({'unfiltered' if args.no_filter else 'filtered to wall/floor-relevant scenes'})")

    results = {}
    if args.model in ("base", "both"):
        print("\n--- Base pretrained model (150-class) ---")
        results["base"] = evaluate_checkpoint(cfg.SEGFORMER_MODEL_NAME, ds)
        _print(results["base"])

    if args.model in ("finetuned", "both"):
        if not os.path.isdir(cfg.FINETUNED_MODEL_DIR):
            print(f"\nNo fine-tuned checkpoint found at {cfg.FINETUNED_MODEL_DIR} — "
                  f"run train_segformer.py first.")
        else:
            print("\n--- Fine-tuned model (wall/floor specialised) ---")
            results["finetuned"] = evaluate_checkpoint(cfg.FINETUNED_MODEL_DIR, ds)
            _print(results["finetuned"])

    out_path = os.path.join(cfg.OUTPUT_DIR, "ade20k_val_comparison.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved comparison to {out_path} — use this table directly in your report.")


def _print(r):
    for cls_name in ("wall", "floor"):
        m = r[cls_name]
        print(f"  {cls_name:5s}: PixelAcc {m['pixel_accuracy']:.3f}  IoU {m['iou']:.3f}  "
              f"Dice {m['dice']:.3f}  Precision {m['precision']:.3f}  "
              f"Recall {m['recall']:.3f}  F1 {m['f1']:.3f}")
    print(f"  (geometric fallback triggered on {r['wall_fallback_rate']*100:.0f}% of images for wall, "
          f"{r['floor_fallback_rate']*100:.0f}% for floor)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="Number of validation images to evaluate on")
    parser.add_argument("--model", choices=["base", "finetuned", "both"], default="both")
    parser.add_argument("--min-relevant-frac", type=float, default=0.03,
                         help="Minimum fraction of wall+floor pixels required to keep an image "
                              "(matches train_segformer.py's filtering threshold)")
    parser.add_argument("--rooms-only", action="store_true", help="Indoor room scenes only (sceneCategories.txt)")
    parser.add_argument("--no-filter", action="store_true",
                         help="Evaluate on raw, unfiltered ADE20K validation images instead "
                              "(includes many non-room scenes — not recommended for reporting)")
    args = parser.parse_args()
    main(args)
