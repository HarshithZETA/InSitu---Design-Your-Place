"""
prepare_study.py — builds the blind user-study material.

Put 6-10 room photos in study_rooms/. For each room three designs are rendered:
  graph : wall colour + floor texture ranked by the knowledge-graph harmony score
          (needs models/cifar_household.pt; skipped otherwise)
  rule  : the Phase-2 rule-based theme (brightness/saturation) -> first palette entry
  random: a random wall colour + random floor texture (control)
Output: study/renders/*.jpg and study/manifest.json (read by user_study_app.py).
    python prepare_study.py --rooms study_rooms
"""
import argparse, glob, json, os
import cv2, numpy as np
import config as cfg
import segmentation as seg
import recommendation as rec
import object_graph as og
from cifar_objects import load_classifier
from texture_mapper import render_design


def main(a):
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    src = cfg.FINETUNED_MODEL_DIR if os.path.isdir(cfg.FINETUNED_MODEL_DIR) else cfg.SEGFORMER_MODEL_NAME
    proc = SegformerImageProcessor.from_pretrained(src)
    model = SegformerForSemanticSegmentation.from_pretrained(src).eval()
    net = load_classifier()
    if net is None:
        print("WARNING: no CIFAR classifier -> 'graph' condition skipped. Run cifar_objects.py first.")
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.out, "renders"), exist_ok=True)
    manifest = {}
    files = sorted(sum([glob.glob(os.path.join(a.rooms, e)) for e in ("*.jpg", "*.jpeg", "*.png")], []))
    for p in files:
        room = os.path.splitext(os.path.basename(p))[0]
        bgr = cv2.imread(p)
        s = 720 / max(bgr.shape[:2])
        if s < 1:
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        wall, floor, _ = seg.get_segformer_masks(bgr, proc, model, use_fallback=False)
        wall, floor = seg.refine_mask_morphology(wall), seg.refine_mask_morphology(floor)
        feats = rec.analyze_room(bgr, wall, floor)
        theme, _, _ = rec.suggest_theme(feats)
        designs = {"rule": dict(wall=cfg.THEMES[theme]["walls"][0], floor=cfg.THEMES[theme]["floors"][0]),
                   "random": dict(wall=str(rng.choice(list(cfg.WALL_COLORS))), floor=str(rng.choice(list(cfg.FLOOR_TEXTURES))))}
        if net is not None:
            objs, _ = og.detect_objects(bgr, wall, floor, net)
            _, _, sug = og.build_graphs(bgr, wall, floor, objs)
            designs["graph"] = dict(wall=sug["wall"][0][0], floor=sug["floor"][0][0])
        manifest[room] = {}
        cv2.imwrite(os.path.join(a.out, "renders", f"{room}_original.jpg"), bgr)
        for cond, d in designs.items():
            fn = f"renders/{room}_{cond}.jpg"
            cv2.imwrite(os.path.join(a.out, fn), render_design(bgr, wall, floor, d["wall"], d["floor"]))
            manifest[room][cond] = dict(file=fn, **d)
        manifest[room]["original"] = f"renders/{room}_original.jpg"
        print(room, {c: (d["wall"], d["floor"]) for c, d in designs.items()})
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=2)
    print(f"{len(manifest)} rooms prepared in {a.out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", default="study_rooms"); ap.add_argument("--out", default="study")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
