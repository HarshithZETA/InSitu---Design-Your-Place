"""
texture_mapper.py — Phase 2 (Module 4)

Applies wall colour and floor texture to the segmented regions.
Floor textures use a real image (textures/<Name>.jpg) if one is present,
tiled and shaded to match the mask; otherwise falls back to the Phase 1
vectorised procedural pattern so the app always works with zero setup.
"""

import os
import cv2
import numpy as np

import config as cfg


# ============================================================
# Wall colour (Module 1 carryover)
# ============================================================

def apply_wall_color(image, wall_mask, color_name):
    overlay = image.copy()
    overlay[wall_mask == 255] = cfg.WALL_COLORS[color_name]
    return cv2.addWeighted(image, 0.40, overlay, 0.60, 0)


# ============================================================
# Procedural floor pattern (Phase 1, unchanged — vectorised, no pixel loops)
# ============================================================

def _procedural_texture_layer(shape, floor_data):
    h, w = shape[:2]
    b, g, r = floor_data["bgr"]
    style = floor_data["style"]
    layer = np.empty((h, w, 3), dtype=np.uint8)

    if style == "h_stripe":
        stripe = 14
        rows = np.arange(h)
        tone = np.where((rows // stripe) % 2 == 0, 18, 0).astype(np.uint8)
        layer[:, :, 0] = np.clip(b + tone, 0, 255)[:, None]
        layer[:, :, 1] = np.clip(g + tone, 0, 255)[:, None]
        layer[:, :, 2] = np.clip(r + tone, 0, 255)[:, None]

    elif style == "checker":
        tile = 24
        rows = np.arange(h)
        cols = np.arange(w)
        R, C = np.meshgrid(rows // tile, cols // tile, indexing="ij")
        tone = np.where((R + C) % 2 == 0, 22, 0).astype(np.uint8)
        layer[:, :, 0] = np.clip(b + tone, 0, 255)
        layer[:, :, 1] = np.clip(g + tone, 0, 255)
        layer[:, :, 2] = np.clip(r + tone, 0, 255)

    elif style == "grid":
        layer[:] = (b, g, r)
        dark = (max(b - 20, 0), max(g - 20, 0), max(r - 20, 0))
        gap = 30
        layer[0:h:gap, :] = dark
        layer[:, 0:w:gap] = dark

    elif style == "diag":
        rows = np.arange(h)
        cols = np.arange(w)
        R, C = np.meshgrid(rows, cols, indexing="ij")
        tone = np.where(((R + C) // 18) % 2 == 0, 18, 0).astype(np.uint8)
        layer[:, :, 0] = np.clip(b + tone, 0, 255)
        layer[:, :, 1] = np.clip(g + tone, 0, 255)
        layer[:, :, 2] = np.clip(r + tone, 0, 255)

    else:  # plain
        layer[:] = (b, g, r)

    return layer


# ============================================================
# Real texture image support (new in Phase 2)
# ============================================================

def _texture_image_path(name):
    fname = name.replace(" ", "_") + ".jpg"
    path = os.path.join(cfg.TEXTURE_DIR, fname)
    return path if os.path.exists(path) else None


def _image_texture_layer(shape, name):
    """Tile a user-supplied texture image (textures/<Name>.jpg) across the
    frame. Falls back to None if no image is present for this texture."""
    path = _texture_image_path(name)
    if path is None:
        return None
    tex = cv2.imread(path)
    if tex is None:
        return None

    h, w = shape[:2]
    th, tw = tex.shape[:2]
    tile_h = max(1, h // 4)
    tile_w = max(1, tile_h * tw // th)
    tex_small = cv2.resize(tex, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

    reps_y = int(np.ceil(h / tile_h))
    reps_x = int(np.ceil(w / tile_w))
    tiled = np.tile(tex_small, (reps_y, reps_x, 1))[:h, :w]
    return tiled


def get_texture_layer(shape, texture_name):
    floor_data = cfg.FLOOR_TEXTURES[texture_name]
    image_layer = _image_texture_layer(shape, texture_name)
    if image_layer is not None:
        return image_layer
    return _procedural_texture_layer(shape, floor_data)


def apply_floor_texture(image, floor_mask, texture_name):
    texture_layer = get_texture_layer(image.shape, texture_name)
    overlay = image.copy()
    overlay[floor_mask == 255] = texture_layer[floor_mask == 255]
    return cv2.addWeighted(image, 0.35, overlay, 0.65, 0)


def render_design(image, wall_mask, floor_mask, wall_color, floor_texture):
    """Convenience wrapper used by app.py, video_processor.py and
    recommendation.py (for generating variations) alike."""
    designed = apply_wall_color(image, wall_mask, wall_color)
    final = apply_floor_texture(designed, floor_mask, floor_texture)
    return final
