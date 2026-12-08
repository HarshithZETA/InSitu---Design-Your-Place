"""
inspect_labels.py — run this BEFORE train_segformer.py

Verifies the assumption the training script depends on: that ADE20K/
scene_parse_150 annotation PNGs are 1-indexed (0 = background/unlabeled,
raw label = model_class_id + 1), so config.WALL_IDS={0} and
config.FLOOR_IDS={3,28,52} (which are SegFormer *model output* class ids)
correspond to raw annotation pixel values {1} and {4,29,53}.

This assumption is well documented upstream, but this project can't verify
it inside its own sandbox (no access to the dataset there), so rather than
silently trust it, this script saves side-by-side images you can eyeball:
original photo | full 150-class colour map | the wall pixels we extracted |
the floor pixels we extracted.

If the "wall" and "floor" panels don't visually match actual walls/floors
in the sample images, adjust WALL_RAW_IDS / FLOOR_RAW_IDS below (or fix
config.WALL_IDS / config.FLOOR_IDS, since these scripts share that source
of truth) before spending hours training on the wrong classes.

Usage:
    python inspect_labels.py --n 8
"""

import argparse
import os

import numpy as np
import cv2

import config as cfg
import ade20k_data

OUT_DIR = os.path.join(cfg.OUTPUT_DIR, "label_inspection")
os.makedirs(OUT_DIR, exist_ok=True)

# Raw annotation ids = model class id + 1 (see module docstring)
WALL_RAW_IDS = {i + 1 for i in cfg.WALL_IDS}
FLOOR_RAW_IDS = {i + 1 for i in cfg.FLOOR_IDS}


def _load_dataset(split="validation"):
    ade20k_data.download_and_extract()
    return ade20k_data.load_split(split)


def _colourize(label_arr, n_classes=151, seed=0):
    rng = np.random.default_rng(seed)
    palette = rng.integers(0, 255, size=(n_classes, 3), dtype=np.uint8)
    palette[0] = (0, 0, 0)
    return palette[label_arr]


def main(n_samples):
    ds = _load_dataset("validation")
    print(f"Loaded validation split: {len(ds)} images")

    for idx in range(min(n_samples, len(ds))):
        sample = ds[idx]
        image = np.array(sample["image"].convert("RGB"))
        raw_label = np.array(sample["annotation"])  # single-channel, values 0-150

        wall_mask = np.isin(raw_label, list(WALL_RAW_IDS)).astype(np.uint8) * 255
        floor_mask = np.isin(raw_label, list(FLOOR_RAW_IDS)).astype(np.uint8) * 255

        colour_map = _colourize(raw_label)

        wall_vis = image.copy()
        wall_vis[wall_mask == 0] = 0
        floor_vis = image.copy()
        floor_vis[floor_mask == 0] = 0

        h, w = image.shape[:2]
        panels = [image, colour_map, wall_vis, floor_vis]
        panels = [cv2.resize(p, (w, h)) for p in panels]
        strip = np.concatenate(panels, axis=1)
        strip_bgr = cv2.cvtColor(strip, cv2.COLOR_RGB2BGR)

        out_path = os.path.join(OUT_DIR, f"sample_{idx:03d}.jpg")
        cv2.imwrite(out_path, strip_bgr)
        print(f"Saved {out_path}  (original | 150-class map | extracted wall | extracted floor)")

    print(f"\nDone. Open the images in {OUT_DIR} and confirm the 'wall' and "
          f"'floor' panels actually highlight walls and floors before training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8, help="Number of validation samples to check")
    args = parser.parse_args()
    main(args.n)
