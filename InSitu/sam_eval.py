"""
sam_eval.py — does SAM / morphological refinement actually help?

For each room image, wall and floor masks are scored against ADE20K ground truth
in three states: raw SegFormer, + morphology, + morphology + MobileSAM.
Metrics: IoU (region), Boundary F1 (tol=3px), Boundary IoU, seconds per image.
If SAM is unavailable the SAM rows are skipped and the report says so.

If SAM does not improve Boundary-F1/IoU by a margin you can defend, DROP the
SAM claim from the paper (report it as a negative result).

SETUP (MobileSAM):
    pip install git+https://github.com/ChaoningZhang/MobileSAM.git timm
    python -c "import segmentation as s; s.download_mobile_sam_checkpoint()"
USAGE:
    python sam_eval.py --n 50 --rooms-only
"""
import argparse, json, os, time
import cv2
import numpy as np

import config as cfg
import segmentation as seg
from boundary_metrics import boundary_f1, boundary_iou
from evaluation import iou_score
from train_segformer import remap_annotation


def main(a):
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    from evaluate_on_ade20k_val import _load_ade20k_val
    src = cfg.FINETUNED_MODEL_DIR if os.path.isdir(cfg.FINETUNED_MODEL_DIR) else cfg.SEGFORMER_MODEL_NAME
    proc = SegformerImageProcessor.from_pretrained(src)
    model = SegformerForSemanticSegmentation.from_pretrained(src).eval()
    sam = seg.load_mobile_sam()
    print("MobileSAM:", "loaded" if sam is not None else "NOT available -> SAM rows skipped")

    ds = _load_ade20k_val(a.n, 0.05, False, rooms_only=a.rooms_only)
    states = ["raw", "morph"] + (["morph+sam"] if sam is not None else [])
    acc = {(s, c): {"iou": [], "bf1": [], "biou": []} for s in states for c in ("wall", "floor")}
    t_state = {s: [] for s in states}; sam_fail = 0; n_sam = 0

    for i in range(len(ds)):
        smp = ds[i]
        bgr = cv2.cvtColor(np.array(smp["image"].convert("RGB")), cv2.COLOR_RGB2BGR)
        gt3 = remap_annotation(np.array(smp["annotation"]))
        gt = {"wall": (gt3 == 1).astype(np.uint8) * 255, "floor": (gt3 == 2).astype(np.uint8) * 255}
        t0 = time.time()
        w, f, _ = seg.get_segformer_masks(bgr, proc, model, use_fallback=False)
        t_raw = time.time() - t0
        pred = {"raw": {"wall": w, "floor": f}}
        t_state["raw"].append(t_raw)
        t0 = time.time()
        wm, fm = seg.refine_mask_morphology(w), seg.refine_mask_morphology(f)
        pred["morph"] = {"wall": wm, "floor": fm}; t_state["morph"].append(t_raw + time.time() - t0)
        if sam is not None:
            t0 = time.time(); out = {}
            for c, m in (("wall", wm), ("floor", fm)):
                r = seg.refine_with_sam(bgr, m, sam)
                n_sam += 1; sam_fail += int(r is m)
                out[c] = r
            pred["morph+sam"] = out; t_state["morph+sam"].append(t_state["morph"][-1] + time.time() - t0)
        for s in states:
            for c in ("wall", "floor"):
                if gt[c].sum() == 0:
                    continue   # class absent in this image
                p = pred[s][c]
                acc[(s, c)]["iou"].append(iou_score(p, gt[c]))
                acc[(s, c)]["bf1"].append(boundary_f1(p, gt[c], 3))
                acc[(s, c)]["biou"].append(boundary_iou(p, gt[c]))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(ds)}")

    res = {f"{s}|{c}": {k: float(np.mean(v)) for k, v in d.items()} for (s, c), d in acc.items()}
    res["seconds_per_image"] = {s: float(np.mean(v)) for s, v in t_state.items()}
    res["sam_silent_fallbacks"] = f"{sam_fail}/{n_sam}" if sam is not None else "n/a"
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "sam_eval.json"), "w"), indent=2)
    md = [f"# Refinement evaluation ({len(ds)} images, mean per image)\n",
          "| State | Class | IoU | Boundary F1 (3px) | Boundary IoU |", "|---|---|---|---|---|"]
    for s in states:
        for c in ("wall", "floor"):
            r = res[f"{s}|{c}"]
            md.append(f"| {s} | {c} | {r['iou']:.3f} | {r['bf1']:.3f} | {r['biou']:.3f} |")
    md.append("\nSeconds/image: " + ", ".join(f"{k} {v:.2f}" for k, v in res["seconds_per_image"].items()))
    md.append(f"\nSAM calls that silently returned the coarse mask: {res['sam_silent_fallbacks']}")
    open(os.path.join(a.out, "sam_eval.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50); ap.add_argument("--rooms-only", action="store_true")
    ap.add_argument("--out", default=os.path.join(cfg.OUTPUT_DIR, "sam_eval"))
    main(ap.parse_args())
