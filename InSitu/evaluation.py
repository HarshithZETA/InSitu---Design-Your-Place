"""
evaluation.py — Phase 2 (Module 10)

Quantitative segmentation accuracy: Pixel Accuracy, IoU, Dice, Precision,
Recall, F1 — computed against LABELED GROUND TRUTH, not guessed.

Important: none of these numbers can be produced without ground-truth
masks. To measure your project's real accuracy:

  1. Collect ~30-50 room images relevant to your use case.
  2. Label the wall and floor regions (e.g. with LabelMe, CVAT, or even a
     simple paint-bucket mask editor) as binary PNG masks (255 = region).
  3. Put them in test_set/images/<name>.jpg and test_set/masks/<name>.png
     (one wall mask + one floor mask per image, or combine as you prefer —
     adjust `load_test_set` below to match your folder convention).
  4. Run evaluate_on_test_set() from app.py's "Model Evaluation" tab.

Only then does 95-96% mean anything — quoting it without this step would
be an unverified number, not a result.
"""

import os
import glob
import cv2
import numpy as np


def pixel_accuracy(pred_mask, gt_mask):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    correct = np.sum(pred == gt)
    total = pred.size
    return correct / total


def iou_score(pred_mask, gt_mask):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return intersection / union if union > 0 else 1.0


def dice_score(pred_mask, gt_mask):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    denom = pred.sum() + gt.sum()
    return (2 * intersection) / denom if denom > 0 else 1.0


def precision_recall_f1(pred_mask, gt_mask):
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_pair(pred_mask, gt_mask):
    """All metrics for a single predicted/ground-truth mask pair. Masks must
    be same shape, binary (0/255 or 0/1)."""
    p, g = (pred_mask > 0), (gt_mask > 0)
    precision, recall, f1 = precision_recall_f1(p, g)
    return {
        "pixel_accuracy": pixel_accuracy(p, g),
        "iou": iou_score(p, g),
        "dice": dice_score(p, g),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def load_test_set(test_set_dir):
    """Expects:
        test_set_dir/images/*.jpg  (or .png)
        test_set_dir/masks/<same-stem>.png   (binary ground-truth mask, wall+floor combined as 255)
    Returns a list of (image_path, mask_path) pairs found on disk."""
    images_dir = os.path.join(test_set_dir, "images")
    masks_dir = os.path.join(test_set_dir, "masks")
    pairs = []
    if not (os.path.isdir(images_dir) and os.path.isdir(masks_dir)):
        return pairs

    for img_path in sorted(glob.glob(os.path.join(images_dir, "*.*"))):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        mask_candidates = glob.glob(os.path.join(masks_dir, stem + ".*"))
        if mask_candidates:
            pairs.append((img_path, mask_candidates[0]))
    return pairs


def evaluate_on_test_set(test_set_dir, segment_fn):
    """segment_fn(image_bgr) -> combined predicted mask (wall|floor union),
    same convention as the ground-truth masks. Runs the whole labeled set
    and returns per-image results plus averages."""
    pairs = load_test_set(test_set_dir)
    if not pairs:
        return None

    per_image = []
    for img_path, mask_path in pairs:
        image_bgr = cv2.imread(img_path)
        gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image_bgr is None or gt_mask is None:
            continue
        pred_mask = segment_fn(image_bgr)
        if pred_mask.shape != gt_mask.shape:
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
        metrics = evaluate_pair(pred_mask, gt_mask)
        metrics["image"] = os.path.basename(img_path)
        per_image.append(metrics)

    if not per_image:
        return None

    keys = ["pixel_accuracy", "iou", "dice", "precision", "recall", "f1"]
    averages = {k: float(np.mean([m[k] for m in per_image])) for k in keys}
    return {"per_image": per_image, "averages": averages, "n": len(per_image)}
