"""
recommendation.py — Phase 2 (Modules 5, 6, 7)

"Generative AI" design suggestion + recommendation engine.

Honesty note: true text-to-image generation (Stable Diffusion XL / FLUX /
ControlNet) is not practical to run live on a CPU-only laptop — a single
image can take several minutes and the checkpoints are multiple gigabytes.
Rather than fake that with a slow/broken demo, the DEFAULT here is a
transparent, feature-driven recommendation engine: it measures real
properties of the room (brightness, wall/floor area, colour temperature)
and scores each design theme against those features, then builds concrete
variations from this project's own colour/texture palette. This is honest,
fast, fully explainable (good for a viva/defence), and still qualifies as
an AI recommendation system (rule + feature based, not just "pick a colour").

An optional `diffusion` mode is included and clearly gated behind a feature
flag for anyone running this on a GPU/Colab who wants true image generation
layered on top — see generate_diffusion_concept() below.
"""

import cv2
import numpy as np

import config as cfg


# ============================================================
# Module 7 — Room feature analysis
# ============================================================

def analyze_room(image_bgr, wall_mask, floor_mask):
    h, w = image_bgr.shape[:2]
    total = h * w

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())  # 0-255

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean())

    wall_pct = float(np.sum(wall_mask == 255)) / total * 100
    floor_pct = float(np.sum(floor_mask == 255)) / total * 100

    # Rough existing wall colour (BGR mean) if a wall was detected at all
    if np.any(wall_mask == 255):
        existing_wall_bgr = image_bgr[wall_mask == 255].mean(axis=0)
    else:
        existing_wall_bgr = np.array([128, 128, 128])

    return {
        "brightness": brightness,
        "saturation": saturation,
        "wall_area_pct": wall_pct,
        "floor_area_pct": floor_pct,
        "existing_wall_bgr": existing_wall_bgr,
    }


# ============================================================
# Module 5 — Theme suggestion (heuristic "generative" step)
# ============================================================

def suggest_theme(features):
    """Score each theme against measured room features and return the best
    match plus a short human-readable justification (useful for a project
    report / viva)."""
    brightness = features["brightness"]
    saturation = features["saturation"]
    wall_pct = features["wall_area_pct"]

    scores = {}
    reasons = {}

    # Bright, low-saturation, wall-dominant room -> Minimal
    scores["Minimal"] = (brightness / 255) * 0.6 + (1 - saturation / 255) * 0.4
    reasons["Minimal"] = "high brightness and low colour saturation suit a minimal palette"

    # Darker, higher-saturation room -> Luxury
    scores["Luxury"] = (1 - brightness / 255) * 0.5 + (saturation / 255) * 0.5
    reasons["Luxury"] = "lower ambient brightness and richer colour suit a luxury palette"

    # Balanced brightness and large wall area -> Modern
    scores["Modern"] = 1 - abs((brightness / 255) - 0.55) - abs((wall_pct / 100) - 0.5) * 0.3
    reasons["Modern"] = "balanced lighting and wall coverage suit clean modern tones"

    # Everything else -> Classic as the safe middle ground
    scores["Classic"] = 0.5
    reasons["Classic"] = "a warm, traditional palette that works in most lighting conditions"

    best_theme = max(scores, key=scores.get)
    return best_theme, reasons[best_theme], scores


# ============================================================
# Module 6 — Multiple AI design variations
# ============================================================

def generate_variations(theme_name, n=4, seed=0):
    """Build n distinct (wall_color, floor_texture) pairs from a theme's
    palette, without repeats where possible."""
    theme = cfg.THEMES[theme_name]
    walls = theme["walls"]
    floors = theme["floors"]

    rng = np.random.default_rng(seed)
    combos = [(w, f) for w in walls for f in floors]
    rng.shuffle(combos)

    variations = []
    seen = set()
    for w, f in combos:
        if (w, f) in seen:
            continue
        seen.add((w, f))
        variations.append({"wall_color": w, "floor_texture": f})
        if len(variations) == n:
            break

    # Pad by reusing combos if the theme palette is smaller than n
    while len(variations) < n and combos:
        variations.append({"wall_color": combos[len(variations) % len(combos)][0],
                            "floor_texture": combos[len(variations) % len(combos)][1]})
    return variations


# ============================================================
# Module 7 — Recommendation engine (colour / flooring / furniture / lighting)
# ============================================================

FURNITURE_TIPS = {
    "Modern":  "Low-profile sofa, matte black metal frames, a single statement chair.",
    "Minimal": "Light wood furniture, hidden storage, one accent piece per wall.",
    "Luxury":  "Velvet upholstery, brass or gold accents, a large area rug under seating.",
    "Classic": "Wooden furniture with turned legs, warm textiles, framed wall art.",
}

LIGHTING_TIPS = {
    "Modern":  "Track lighting or recessed spots; keep colour temperature around 4000K.",
    "Minimal": "Large windows left uncovered, plus one soft warm-white floor lamp.",
    "Luxury":  "Layered lighting — chandelier or pendant, plus warm 2700K accent lamps.",
    "Classic": "Warm-white ambient lighting with a table lamp and wall sconces.",
}


def recommend(theme_name, features):
    return {
        "wall_colors": cfg.THEMES[theme_name]["walls"],
        "floorings": cfg.THEMES[theme_name]["floors"],
        "furniture": FURNITURE_TIPS[theme_name],
        "lighting": LIGHTING_TIPS[theme_name],
        "note": (
            f"Recommended for a room measured at {features['brightness']:.0f}/255 "
            f"brightness, {features['wall_area_pct']:.1f}% wall coverage and "
            f"{features['floor_area_pct']:.1f}% floor coverage."
        ),
    }


# ============================================================
# Optional true diffusion concept art (GPU/Colab only — off by default)
# ============================================================

def generate_diffusion_concept(image_bgr, theme_name, model_name=None):
    """Optional path for true generative image concepts using a small SD
    checkpoint via diffusers. NOT recommended on CPU-only machines: expect
    multiple minutes per image and several GB of RAM/disk. Returns a PIL
    Image, or raises RuntimeError with a clear message if diffusers/torch-gpu
    aren't available so the caller can show that to the user instead of
    crashing the app."""
    try:
        from diffusers import StableDiffusionPipeline
        import torch as _torch
    except ImportError as e:
        raise RuntimeError(
            "Diffusion mode requires `pip install diffusers accelerate`. "
            "This mode is intended for a GPU/Colab environment, not a CPU laptop."
        ) from e

    model_name = model_name or cfg.DIFFUSION_MODEL_NAME
    device = "cuda" if _torch.cuda.is_available() else "cpu"
    if device == "cpu":
        raise RuntimeError(
            "No GPU detected. Diffusion image generation on CPU is impractically "
            "slow for a live demo — use the default heuristic mode instead, or run "
            "this function on a GPU/Colab session."
        )

    pipe = StableDiffusionPipeline.from_pretrained(model_name, torch_dtype=_torch.float16)
    pipe = pipe.to(device)
    prompt = f"a {theme_name.lower()} style interior room, photorealistic, interior design"
    result = pipe(prompt, num_inference_steps=25)
    return result.images[0]
