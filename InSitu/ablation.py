"""
ablation.py — ablation + model comparison (inference only, no training).

Answers, with measured numbers:
  * raw model vs. geometric fallback            (fallback on/off)
  * which ADE20K ids count as "floor"           ({floor}, {floor,rug}, {floor,rug,path})
  * morphological refinement on/off
  * SegFormer-B0 vs B2 vs B5 (150-class) vs your fine-tuned B0 (3-class)
  * WHY floor precision is low: which ground-truth classes the model
    mislabels as floor (rug? path? earth? ...)

Each image is run through each network ONCE; all variants are derived from the
cached class map, so adding variants is cheap.

USAGE
    python ablation.py --n 200 --rooms-only --models base,finetuned
    python ablation.py --n 200 --rooms-only --models base,finetuned,b2,b5
Outputs: outputs/ablation/ablation.md, ablation.json, ablation.png
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import segmentation as seg
from evaluation_report import confusion_3class, metrics_from_cm
from train_segformer import remap_annotation, FLOOR_RAW_IDS

MODEL_SOURCES = {
    "base": ("nvidia/segformer-b0-finetuned-ade-512-512", "B0 pretrained (150-class)"),
    "finetuned": (cfg.FINETUNED_MODEL_DIR, "B0 fine-tuned (3-class)"),
    "b2": ("nvidia/segformer-b2-finetuned-ade-512-512", "B2 pretrained (150-class)"),
    "b5": ("nvidia/segformer-b5-finetuned-ade-640-640", "B5 pretrained (150-class)"),
}
FLOOR_SETS = {"floor": {3}, "floor+rug": {3, 28}, "floor+rug+path": {3, 28, 52}}


def class_map(image_bgr, processor, model, max_dim=512):
    """Original-resolution argmax class map (same preprocessing as the app)."""
    import torch
    import torch.nn.functional as F
    h, w = image_bgr.shape[:2]
    sc = min(max_dim / h, max_dim / w, 1.0)
    small = cv2.resize(image_bgr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else image_bgr
    inp = processor(images=Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), return_tensors="pt")
    with torch.no_grad():
        lg = model(**inp).logits
    lg = F.interpolate(lg, size=inp["pixel_values"].shape[-2:], mode="bilinear", align_corners=False)
    cm = lg.argmax(1).squeeze().numpy().astype(np.uint8)
    return cv2.resize(cm, (w, h), interpolation=cv2.INTER_NEAREST)


def masks_from_map(cmap, is3, floor_ids):
    if is3:
        return cmap == 1, cmap == 2
    wall = cmap == 0
    floor = np.isin(cmap, list(floor_ids))
    return wall, floor


def to_pred3(wall, floor, fallback, morph):
    w = wall.astype(np.uint8) * 255
    f = floor.astype(np.uint8) * 255
    if morph:
        w = seg.refine_mask_morphology(w)
        f = seg.refine_mask_morphology(f)
    if fallback:
        w, f, _, _ = seg.apply_geometric_fallback(w, f)
    p = np.zeros(w.shape, np.uint8)
    p[w == 255] = 1
    p[f == 255] = 2
    return p


def build_variants(model_key, is3):
    out = []
    floor_sets = {"3-class head": None} if is3 else FLOOR_SETS
    for fs_name, fs in floor_sets.items():
        for fb in (False, True):
            for mo in (False, True):
                out.append(dict(model=model_key, floor_set=fs_name, floor_ids=fs, fallback=fb, morph=mo))
    return out


def vname(v):
    return f"{v['model']} / {v['floor_set']} / fallback={'on' if v['fallback'] else 'off'} / morph={'on' if v['morph'] else 'off'}"


def run(args):
    import ade20k_data
    from evaluate_on_ade20k_val import _load_ade20k_val
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation, AutoConfig

    ade20k_data.download_and_extract()
    ds = _load_ade20k_val(args.n, args.min_relevant_frac, args.no_filter, rooms_only=args.rooms_only)
    n = len(ds)
    print(f"Ablation on {n} images")

    id2label = None
    results, fp_hist, timing = {}, {}, {}
    for key in [m.strip() for m in args.models.split(",")]:
        src, title = MODEL_SOURCES[key]
        if key == "finetuned" and not os.path.isdir(src):
            print("skip finetuned (no checkpoint)"); continue
        try:
            proc = SegformerImageProcessor.from_pretrained(src)
            model = SegformerForSemanticSegmentation.from_pretrained(src).eval()
        except Exception as e:
            print(f"skip {key}: {e}"); continue
        is3 = model.config.num_labels == 3
        if not is3 and id2label is None:
            id2label = {int(k): v for k, v in model.config.id2label.items()}
        variants = build_variants(key, is3)
        cms = [np.zeros((3, 3), np.int64) for _ in variants]
        fp = {}
        t_inf = 0.0
        for i in range(n):
            s = ds[i]
            bgr = cv2.cvtColor(np.array(s["image"].convert("RGB")), cv2.COLOR_RGB2BGR)
            raw = np.array(s["annotation"])
            gt3 = remap_annotation(raw)
            t0 = time.time(); cmap = class_map(bgr, proc, model); t_inf += time.time() - t0
            for vi, v in enumerate(variants):
                w, f = masks_from_map(cmap, is3, v["floor_ids"])
                cms[vi] += confusion_3class(to_pred3(w, f, v["fallback"], v["morph"]), gt3)
            if not is3:  # what does the model call floor that is not floor in GT?
                _, f = masks_from_map(cmap, False, cfg.FLOOR_IDS)
                bad = f & (gt3 != 2)
                for r, c in zip(*np.unique(raw[bad], return_counts=True)):
                    fp[int(r)] = fp.get(int(r), 0) + int(c)
            if (i + 1) % 25 == 0:
                print(f"  {key}: {i + 1}/{n}")
        timing[key] = t_inf / n
        for v, cm in zip(variants, cms):
            m = metrics_from_cm(cm)
            results[vname(v)] = dict(spec={k: (sorted(x) if isinstance(x, set) else x) for k, x in v.items()},
                                     metrics=m, title=title)
        if fp:
            tot = sum(fp.values())
            fp_hist[key] = [(("%s" % (id2label.get(r - 1, r) if id2label else r)), c / tot)
                            for r, c in sorted(fp.items(), key=lambda kv: -kv[1])[:10]]
    return results, fp_hist, timing, n


def write(results, fp_hist, timing, n, out_dir, args):
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"n": n, "results": results, "floor_fp_by_gt_class": fp_hist, "sec_per_image": timing},
              open(os.path.join(out_dir, "ablation.json"), "w"), indent=2, default=float)

    rows = []
    for name, r in results.items():
        m = r["metrics"]; pc = m["per_class"]
        rows.append((name, pc["wall"]["iou"], pc["floor"]["iou"], pc["floor"]["precision"],
                     pc["floor"]["recall"], m["overall_pixel_accuracy_3class"], m["mIoU_wall_floor"]))
    md = [f"# Ablation ({n} images{', room scenes only' if args.rooms_only else ''})\n",
          "| Variant | Wall IoU | Floor IoU | Floor precision | Floor recall | 3-class pixel acc. | mIoU (wall,floor) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| " + r[0] + " | " + " | ".join("n/a" if x is None else f"{x:.3f}" for x in r[1:]) + " |")
    md.append("\n## Inference time per image (CPU/GPU as run)\n")
    md += [f"- {k}: {v * 1000:.0f} ms" for k, v in timing.items()]
    md.append("\n## Pixels the 150-class model calls *floor* that are not floor in ground truth\n")
    for k, lst in fp_hist.items():
        md.append(f"**{k}** (share of all false-positive floor pixels):")
        md += [f"- {n_}: {c * 100:.1f}%" for n_, c in lst]
    open(os.path.join(out_dir, "ablation.md"), "w").write("\n".join(md))

    labels = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * len(rows))))
    y = np.arange(len(rows))
    ax.barh(y - .2, [r[1] for r in rows], .4, label="wall IoU")
    ax.barh(y + .2, [r[2] for r in rows], .4, label="floor IoU")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6); ax.invert_yaxis(); ax.legend()
    ax.set_xlabel("IoU (pooled pixels)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "ablation.png"), dpi=130); plt.close(fig)
    print(f"Wrote {out_dir}/ablation.md, .json, .png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--models", default="base,finetuned")
    ap.add_argument("--rooms-only", action="store_true")
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--min-relevant-frac", type=float, default=0.03)
    ap.add_argument("--out", default=os.path.join(cfg.OUTPUT_DIR, "ablation"))
    a = ap.parse_args()
    R, FP, T, N = run(a)
    write(R, FP, T, N, a.out, a)
