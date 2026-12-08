"""
ade20k_data.py

Local, script-free ADE20K / MIT Scene Parsing Benchmark loader.

Why this exists instead of `datasets.load_dataset(...)`: the HF hub repos
for this dataset (`scene_parse_150`, `zhoubolei/scene_parse_150`) still ship
a Python *loading script*, and current versions of the `datasets` library
refuse to execute any loading script at all — this is a library-wide policy
change, not something fixable with `trust_remote_code=True`. Neither HF path
loads on a recent `datasets` install (e.g. on Colab).

Instead, this module downloads the same underlying data directly from its
original, non-HF source: the official MIT CSAIL scene parsing benchmark
archive. This is also what most non-HF training frameworks (mmsegmentation,
gluon-cv, chainercv) use directly.

Layout after extraction:
    data/ADEChallengeData2016/
        images/{training,validation}/ADE_train_00000001.jpg ...
        annotations/{training,validation}/ADE_train_00000001.png ...

Annotation PNGs are single-channel, values 0-150: 0 = background/unlabeled,
1-150 = the 150 ADE20K benchmark classes (1-indexed) — same convention the
rest of this project's scripts already assume.
"""

import glob
import os
import zipfile

import requests
from PIL import Image

import config as cfg

ADE20K_URL = "http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"
DATA_ROOT = os.path.join(cfg.BASE_DIR, "data")
ADE20K_ROOT = os.path.join(DATA_ROOT, "ADEChallengeData2016")


def download_and_extract(force=False, url=None):
    """Idempotent: skips the ~1GB download/extract if the data already
    exists. Safe to call at the top of every script that needs the dataset."""
    url = url or ADE20K_URL
    os.makedirs(DATA_ROOT, exist_ok=True)
    markers = [os.path.join(ADE20K_ROOT, "images", d) for d in ("training", "validation")]

    if any(os.path.isdir(m) and os.listdir(m) for m in markers) and not force:
        print(f"ADE20K already present at {ADE20K_ROOT} — skipping download.")
        return

    zip_path = os.path.join(DATA_ROOT, "ADEChallengeData2016.zip")
    if not os.path.exists(zip_path) or force:
        print(f"Downloading {url} (~1GB, one-time)...")
        try:
            resp = requests.get(url, stream=True, timeout=120)
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Could not download ADE20K from {url} ({e}).\n"
                "If this keeps failing (network restrictions, mirror down, etc.), "
                "get the archive another way and place it manually:\n"
                f"  1. Download 'ADE20K Scene Parsing' from Kaggle "
                "(kaggle.com/datasets/ipythonx/ade20k-scene-parsing) or any other "
                "ADE20K/ADEChallengeData2016 mirror.\n"
                f"  2. Put the zip at: {zip_path}\n"
                "  3. Re-run this script — it will detect and extract the existing zip "
                "instead of re-downloading.\n"
                "  (If a mirror's internal folder layout differs, it must end up as "
                f"{ADE20K_ROOT}/images/{{training,validation}} and "
                f"{ADE20K_ROOT}/annotations/{{training,validation}}.)"
            ) from e

        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {downloaded / 1e6:.0f}MB / {total / 1e6:.0f}MB ({pct:.1f}%)", end="", flush=True)
        print()
    else:
        print("Zip already downloaded, extracting...")

    print("Extracting (a minute or two)...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_ROOT)
    print(f"Done. Data at {ADE20K_ROOT}")


class ADE20KFolder:
    """Minimal drop-in replacement for the HF `Dataset` split object this
    project's scripts were written against: supports `len()`, integer
    indexing -> {"image": PIL.Image RGB, "annotation": PIL.Image L-mode
    0-150}, and a `.select(indices)` method."""

    SPLIT_DIRS = {"train": "training", "training": "training",
                  "validation": "validation", "val": "validation"}

    def __init__(self, split, root=None, _paths=None):
        root = root or ADE20K_ROOT
        split_dir = self.SPLIT_DIRS[split]
        self.image_dir = os.path.join(root, "images", split_dir)
        self.ann_dir = os.path.join(root, "annotations", split_dir)

        if _paths is not None:
            self.image_paths = _paths
            return

        if not os.path.isdir(self.image_dir):
            raise FileNotFoundError(
                f"{self.image_dir} not found. Run `python download_ade20k.py` first "
                f"(or just re-run this script — it downloads automatically)."
            )
        self.image_paths = sorted(glob.glob(os.path.join(self.image_dir, "*.jpg")))

    def __len__(self):
        return len(self.image_paths)

    def _ann_path_for(self, image_path):
        stem = os.path.splitext(os.path.basename(image_path))[0]
        return os.path.join(self.ann_dir, stem + ".png")

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        annotation = Image.open(self._ann_path_for(image_path))
        return {"image": image, "annotation": annotation}

    def select(self, indices):
        return ADE20KFolder(
            split="training" if "training" in self.image_dir else "validation",
            root=os.path.dirname(os.path.dirname(self.image_dir)),
            _paths=[self.image_paths[i] for i in indices],
        )


def load_split(split):
    return ADE20KFolder(split)


# ---------------------------------------------------------------
# Scene categories (sceneCategories.txt) -> room-only test sets
# ---------------------------------------------------------------
# Official file, one line per image:  "ADE_val_00000001 bedroom"
# (older/newer copies sometimes use "ADE_val_00000001.jpg bedroom"; both parse.)
ROOM_SCENES = {
    "bedroom", "bedchamber", "living_room", "kitchen", "dining_room", "home_office",
    "bathroom", "hotel_room", "dorm_room", "nursery", "childs_room", "playroom",
    "youth_hostel", "attic", "basement", "corridor", "hallway", "pantry", "closet",
    "dressing_room", "television_room", "waiting_room", "office", "living-room",
}
HOME_SCENES = {"bedroom", "bedchamber", "living_room", "kitchen", "dining_room",
               "home_office", "bathroom", "nursery", "childs_room", "playroom",
               "television_room"}


def load_scene_categories(root=None):
    """Returns {image_stem: scene_name}. Raises a clear error if the file is
    missing (it ships in the root of ADEChallengeData2016.zip)."""
    root = root or ADE20K_ROOT
    path = os.path.join(root, "sceneCategories.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. It is part of ADEChallengeData2016.zip; "
            "re-extract the archive or pass rooms_only=False.")
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            stem = os.path.splitext(parts[0])[0]
            out[stem] = parts[1].lower()
    return out


def select_scenes(ds, scenes=None, root=None):
    """Subset of an ADE20KFolder whose images belong to `scenes`
    (default ROOM_SCENES). Returns (subset, {scene: count})."""
    scenes = {s.lower() for s in (scenes or ROOM_SCENES)}
    cats = load_scene_categories(root)
    keep, counts = [], {}
    for i, p in enumerate(ds.image_paths):
        sc = cats.get(os.path.splitext(os.path.basename(p))[0])
        if sc in scenes:
            keep.append(i)
            counts[sc] = counts.get(sc, 0) + 1
    return ds.select(keep), counts
