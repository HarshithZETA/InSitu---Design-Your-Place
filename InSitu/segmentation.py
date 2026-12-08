"""
segmentation.py — Phase 2
SegFormer semantic segmentation + morphological refinement + optional
MobileSAM boundary refinement.

This module has NO streamlit dependency so it can be unit-tested and reused
by both app.py (live UI) and video_processor.py (batch video pipeline).
"""

import os
import cv2
import numpy as np
from PIL import Image

import config as cfg

# NOTE: torch/transformers are imported lazily inside the functions that need
# them. This keeps segmentation.py importable (e.g. for unit-testing the pure
# OpenCV morphology/SAM-glue logic) even in environments where the ~800MB
# CPU torch wheel isn't installed yet.


def _torch():
    import torch
    torch.set_num_threads(cfg.CPU_THREADS)
    return torch


# ============================================================
# SegFormer
# ============================================================

def load_segformer():
    """Load SegFormer processor + model. Call once and cache the result
    (e.g. via st.cache_resource in app.py).

    If a fine-tuned checkpoint exists at config.FINETUNED_MODEL_DIR (produced
    by train_segformer.py) and config.PREFER_FINETUNED is True, that 3-class
    (other/wall/floor) checkpoint is loaded instead of the base 150-class
    pretrained model. get_segformer_masks() below detects which one it got
    and reads class ids accordingly, so nothing else needs to change."""
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

    source = cfg.SEGFORMER_MODEL_NAME
    if cfg.PREFER_FINETUNED and os.path.isdir(cfg.FINETUNED_MODEL_DIR) and \
            os.path.exists(os.path.join(cfg.FINETUNED_MODEL_DIR, "config.json")):
        source = cfg.FINETUNED_MODEL_DIR

    processor = SegformerImageProcessor.from_pretrained(source)
    model = SegformerForSemanticSegmentation.from_pretrained(source)
    model.eval()
    return processor, model


def apply_geometric_fallback(wall_mask, floor_mask):
    """Top-65% wall rectangle if <5% wall found; bottom-35% floor rectangle if
    <3% floor found. Measured to HURT accuracy (see ablation.py), so the app
    keeps it off unless cfg.USE_GEOMETRIC_FALLBACK is set."""
    h, w = wall_mask.shape[:2]
    total = h * w
    wf = ff = False
    wall_mask, floor_mask = wall_mask.copy(), floor_mask.copy()
    if np.sum(wall_mask == 255) < total * 0.05:
        cv2.fillPoly(wall_mask, np.array([[(0, 0), (w, 0), (w, int(h * .65)), (0, int(h * .65))]]), 255)
        wf = True
    if np.sum(floor_mask == 255) < total * 0.03:
        cv2.fillPoly(floor_mask, np.array([[(0, int(h * .65)), (w, int(h * .65)), (w, h), (0, h)]]), 255)
        ff = True
    return wall_mask, floor_mask, wf, ff


def get_segformer_masks(image_bgr, processor, model, max_dim=None, use_fallback=None):
    """Run SegFormer on a BGR image, return (wall_mask, floor_mask, meta) at
    the original resolution. meta contains timing + fallback info used by
    analytics.py."""
    import time
    torch = _torch()
    import torch.nn.functional as F
    t0 = time.time()

    if use_fallback is None:
        use_fallback = cfg.USE_GEOMETRIC_FALLBACK
    max_dim = max_dim or cfg.MAX_DIM
    h_orig, w_orig = image_bgr.shape[:2]

    scale = min(max_dim / h_orig, max_dim / w_orig, 1.0)
    small = image_bgr
    if scale < 1.0:
        small = cv2.resize(
            image_bgr, (int(w_orig * scale), int(h_orig * scale)),
            interpolation=cv2.INTER_AREA,
        )
    h_s, w_s = small.shape[:2]

    pil_image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    inputs = processor(images=pil_image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    # IMPORTANT: SegFormer's processor always resizes to a FIXED SQUARE size
    # internally (e.g. 512x512), regardless of the original image's aspect
    # ratio. The model's logits correspond spatially to THAT square, not to
    # `small`'s (possibly non-square) shape. Upsampling to `small`'s shape
    # here would silently warp the mask before the final resize below —
    # interpolate to the actual processed size instead, then do the single
    # aspect-correcting resize to the original image dimensions.
    processed_size = inputs["pixel_values"].shape[-2:]
    logits = F.interpolate(
        outputs.logits, size=processed_size, mode="bilinear", align_corners=False
    )
    probs = torch.softmax(logits, dim=1)
    seg_small = logits.argmax(dim=1).squeeze().numpy().astype(np.uint8)
    conf_small = probs.max(dim=1).values.squeeze().numpy()

    seg_map = cv2.resize(seg_small, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
    conf_map = cv2.resize(conf_small, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)

    wall_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
    floor_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)

    if getattr(model.config, "num_labels", 150) == 3:
        # Fine-tuned wall/floor-specialised model: 0=other, 1=wall, 2=floor
        wall_mask[seg_map == 1] = 255
        floor_mask[seg_map == 2] = 255
    else:
        # Base 150-class ADE20K model
        for i in cfg.WALL_IDS:
            wall_mask[seg_map == i] = 255
        for i in cfg.FLOOR_IDS:
            floor_mask[seg_map == i] = 255

    wall_fallback = floor_fallback = False
    if use_fallback:
        wall_mask, floor_mask, wall_fallback, floor_fallback = apply_geometric_fallback(wall_mask, floor_mask)

    # Mean model confidence restricted to the wall+floor region — a proxy
    # "confidence score" reported on the analytics dashboard. Not the same
    # as ground-truth accuracy (see evaluation.py for that).
    region = (wall_mask == 255) | (floor_mask == 255)
    confidence = float(conf_map[region].mean()) if region.any() else 0.0

    meta = {
        "inference_time": time.time() - t0,
        "wall_fallback": wall_fallback,
        "floor_fallback": floor_fallback,
        "confidence": confidence,
        "resized_to": (w_s, h_s),
    }
    return wall_mask, floor_mask, meta


# ============================================================
# Morphological boundary refinement (Module 3)
# ============================================================

def refine_mask_morphology(mask, kernel_size=7):
    """Closing -> opening -> hole filling -> light dilation. Cleans up
    speckle noise and closes small gaps left by the segmentation model."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    # Hole filling via flood-fill from the border on the inverse mask
    h, w = opened.shape
    flood = opened.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    filled = opened | flood_inv

    dilated = cv2.dilate(filled, kernel, iterations=1)
    return dilated


# ============================================================
# Optional MobileSAM boundary refinement (Module 2)
# ============================================================

_sam_predictor = None


def sam_available():
    try:
        import mobile_sam  # noqa: F401
        return os.path.exists(cfg.MOBILE_SAM_CHECKPOINT)
    except ImportError:
        return False


def download_mobile_sam_checkpoint():
    """Downloads the ~40MB MobileSAM checkpoint if missing. Call explicitly
    from the UI (behind a button), not automatically, since it needs network
    access and the user should opt in."""
    import urllib.request
    if not os.path.exists(cfg.MOBILE_SAM_CHECKPOINT):
        urllib.request.urlretrieve(cfg.MOBILE_SAM_URL, cfg.MOBILE_SAM_CHECKPOINT)
    return cfg.MOBILE_SAM_CHECKPOINT


def load_mobile_sam():
    """Load MobileSAM predictor. Returns None if the package/checkpoint
    isn't available so callers can gracefully skip SAM refinement."""
    global _sam_predictor
    if _sam_predictor is not None:
        return _sam_predictor
    try:
        from mobile_sam import sam_model_registry, SamPredictor
        if not os.path.exists(cfg.MOBILE_SAM_CHECKPOINT):
            return None
        sam = sam_model_registry[cfg.MOBILE_SAM_MODEL_TYPE](checkpoint=cfg.MOBILE_SAM_CHECKPOINT)
        sam.eval()
        _sam_predictor = SamPredictor(sam)
        return _sam_predictor
    except Exception:
        return None


def refine_with_sam(image_bgr, coarse_mask, predictor):
    """Use the coarse SegFormer+morphology mask to derive a bounding box and
    a couple of interior/exterior point prompts, then ask SAM for a sharper
    mask of the same region. Falls back to the coarse mask on any failure —
    this must never crash the pipeline."""
    if predictor is None:
        return coarse_mask
    try:
        ys, xs = np.where(coarse_mask == 255)
        if len(xs) == 0:
            return coarse_mask
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        predictor.set_image(image_rgb)

        # A modest grid of positive points sampled from inside the coarse mask
        rng = np.random.default_rng(0)
        idx = rng.choice(len(xs), size=min(8, len(xs)), replace=False)
        point_coords = np.stack([xs[idx], ys[idx]], axis=1)
        point_labels = np.ones(len(idx))

        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=np.array([x0, y0, x1, y1]),
            multimask_output=True,
        )
        best = masks[int(np.argmax(scores))]
        return (best.astype(np.uint8)) * 255
    except Exception:
        return coarse_mask


# ============================================================
# One-call pipeline used by both the live UI and the video processor
# ============================================================

def segment_room(image_bgr, processor, model, use_sam=False, sam_predictor=None):
    """Full Module 1+2+3 pipeline for a single frame:
    SegFormer -> morphological refinement -> optional SAM refinement.
    Returns (wall_mask, floor_mask, meta)."""
    wall_mask, floor_mask, meta = get_segformer_masks(image_bgr, processor, model)

    wall_mask = refine_mask_morphology(wall_mask)
    floor_mask = refine_mask_morphology(floor_mask)

    if use_sam and sam_predictor is not None:
        wall_mask = refine_with_sam(image_bgr, wall_mask, sam_predictor)
        floor_mask = refine_with_sam(image_bgr, floor_mask, sam_predictor)
        meta["sam_applied"] = True
    else:
        meta["sam_applied"] = False

    return wall_mask, floor_mask, meta
