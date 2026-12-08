"""
In Situ: Design Your Place — Phase 2
Central configuration. Change behaviour here without touching module code.
"""

import os

# ---------------------------------------------------------------
# Folder layout
# ---------------------------------------------------------------
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR    = os.path.join(BASE_DIR, "uploads")
FRAME_DIR     = os.path.join(BASE_DIR, "frames")
OUTPUT_DIR    = os.path.join(BASE_DIR, "outputs")
MODEL_DIR     = os.path.join(BASE_DIR, "models")
TEXTURE_DIR   = os.path.join(BASE_DIR, "textures")
TEST_SET_DIR  = os.path.join(BASE_DIR, "test_set")   # image/ + mask/ pairs for evaluation.py

for _d in (UPLOAD_DIR, FRAME_DIR, OUTPUT_DIR, MODEL_DIR, TEXTURE_DIR, TEST_SET_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------
# CPU thread limits
# ---------------------------------------------------------------
CPU_THREADS = 2

# ---------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------
SEGFORMER_MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
MAX_DIM   = 512   # resize before SegFormer inference
MAX_VIDEO = 720   # cap frame resolution during extraction

# These are ids in the pretrained model's 150-class OUTPUT (0-indexed).
# train_segformer.py / inspect_labels.py convert these to the corresponding
# raw ADE20K annotation ids (which are 1-indexed, id+1) when reading ground truth.
WALL_IDS  = {0}
FLOOR_IDS = {3, 28, 52}

# Where train_segformer.py saves its fine-tuned wall/floor-specialised
# checkpoint. If this folder exists and contains a valid model, segmentation.py's
# load_segformer() uses it automatically instead of the base 150-class model.
FINETUNED_MODEL_DIR = os.path.join(MODEL_DIR, "segformer-wallfloor-finetuned")
PREFER_FINETUNED = True

# Geometric fallback rectangles (top 65% wall / bottom 35% floor when the model
# finds too little). MEASURED to hurt: on 200 ADE20K val images it cut floor IoU
# from 0.733 to 0.456 (fine-tuned). So it is OFF by default. See ablation.py.
USE_GEOMETRIC_FALLBACK = False

# SAM / MobileSAM boundary refinement — optional, OFF by default.
# MobileSAM (~40MB) is used instead of full SAM (~375MB-2.4GB) because it is the
# only variant that runs a single-image refinement pass in a few seconds on CPU.
# Even so, this is a meaningful cost per frame, hence off by default for video.
ENABLE_SAM_DEFAULT     = False
MOBILE_SAM_CHECKPOINT  = os.path.join(MODEL_DIR, "mobile_sam.pt")
MOBILE_SAM_URL         = "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt"
MOBILE_SAM_MODEL_TYPE  = "vit_t"

# Video-to-video: process every Nth frame with SegFormer/SAM, propagate the mask
# to the skipped frames in between. This is what makes CPU video processing feasible.
DEFAULT_FRAME_SKIP = 4

# ---------------------------------------------------------------
# Generative design module
# ---------------------------------------------------------------
# "heuristic": rule/feature based theme + palette suggestion. Fast, deterministic,
#              runs anywhere. This is the default and what the demo should rely on.
# "diffusion": true image generation (diffusers + a small SD checkpoint). Left as an
#              optional, clearly-labelled path for GPU/Colab use — NOT recommended
#              on a CPU-only laptop, where a single image can take several minutes.
GENERATIVE_MODE_DEFAULT = "heuristic"
DIFFUSION_MODEL_NAME = "segmind/small-sd"  # only used if generative_mode == "diffusion"

# ---------------------------------------------------------------
# Wall colours (BGR, for OpenCV)
# ---------------------------------------------------------------
WALL_COLORS = {
    "Cream":        (180, 220, 220),
    "Sky Blue":     (255, 200, 180),
    "Warm Gray":    (180, 180, 180),
    "Sage Green":   (154, 220, 180),
    "Blush Pink":   (200, 190, 230),
    "Terracotta":   (100, 140, 200),
    "Dusty Lilac":  (200, 168, 196),
    "Warm White":   (224, 237, 240),
    "Navy Mist":    (188, 160, 138),
    "Ochre":        (100, 168, 200),
    "Charcoal":     (60,  60,  60),
    "Ivory":        (225, 240, 245),
}

# ---------------------------------------------------------------
# Floor textures — procedural pattern by default. Drop a real image at
# textures/<Name>.jpg (matching the key below, spaces->underscores) and
# texture_mapper.py will warp that image onto the floor instead.
# ---------------------------------------------------------------
FLOOR_TEXTURES = {
    "Oak Wood":     {"bgr": (30,  55,  80),  "style": "h_stripe"},
    "Marble":       {"bgr": (200, 205, 210), "style": "plain"},
    "Cement Tiles": {"bgr": (155, 140, 140), "style": "checker"},
    "Dark Walnut":  {"bgr": (15,  30,  45),  "style": "h_stripe"},
    "Terracotta":   {"bgr": (70,  100, 170), "style": "grid"},
    "White Marble": {"bgr": (220, 225, 230), "style": "plain"},
    "Herringbone":  {"bgr": (72,  120, 160), "style": "diag"},
    "Slate":        {"bgr": (112, 100, 90),  "style": "diag"},
    "Granite":      {"bgr": (90,  95,  100), "style": "checker"},
    "Wallpaper":    {"bgr": (150, 170, 210), "style": "grid"},
}

# Theme -> palette mapping used by the recommendation engine to build variations
THEMES = {
    "Modern":  {"walls": ["Warm Gray", "Charcoal", "Sky Blue"],       "floors": ["Marble", "Granite", "Cement Tiles"]},
    "Minimal": {"walls": ["Warm White", "Ivory", "Cream"],            "floors": ["White Marble", "Oak Wood"]},
    "Luxury":  {"walls": ["Navy Mist", "Dusty Lilac", "Ochre"],       "floors": ["Herringbone", "White Marble", "Dark Walnut"]},
    "Classic": {"walls": ["Terracotta", "Sage Green", "Blush Pink"],  "floors": ["Oak Wood", "Terracotta", "Slate"]},
}
