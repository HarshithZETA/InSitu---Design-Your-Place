"""
case_study.py — ground-truth vs prediction for ONE home room.

Produces, for a single reference room (a bedroom / living room from ADE20K by
default, or your own photo + hand-made mask):
  1. segmentation: image | ground truth | prediction | error map (TP/FP/FN)
     with pixel accuracy, IoU, Dice, precision, recall and the 3x3 confusion matrix
  2. object detection (CIFAR-100 classifier on segmentation-derived proposals),
     compared with ground-truth objects from the ADE20K annotation
  3. the WALL and FLOOR knowledge graphs, predicted and from ground truth,
     with an agreement score
  4. a redesigned render using the graph's top wall colour / floor texture

USAGE
    # ADE20K reference room (needs the dataset; sceneCategories.txt picks the scene)
    python case_study.py --scene bedroom --index 0
    python case_study.py --scene living_room --index 2
    # your own home photo with a 3-class mask PNG (0=other, 1=wall, 2=floor)
    python case_study.py --image home.jpg --gt home_gt.png
    # your own photo, no ground truth -> prediction + graphs only
    python case_study.py --image home.jpg
Run `python cifar_objects.py` first (object detection needs the trained classifier).
"""
import argparse
import json
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import segmentation as seg
import object_graph as og
from cifar_objects import load_classifier, HOUSEHOLD
from evaluation_report import confusion_3class, metrics_from_cm
from texture_mapper import render_design

KEYWORDS = {"bed": ["bed"], "chair": ["chair", "armchair", "swivel chair"], "couch": ["sofa", "couch"],
            "table": ["table", "desk"], "wardrobe": ["wardrobe", "cabinet"], "clock": ["clock"],
            "lamp": ["lamp", "light"], "television": ["television", "tv"], "telephone": ["telephone", "phone"],
            "keyboard": ["keyboard"]}


def name_to_household(name):
    n = name.lower()
    for cat, keys in KEYWORDS.items():
        if any(k in n for k in keys):
            return cat
    return None


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u else 0.0


def gt_objects_from_ade(raw, id2label, wall_gt, floor_gt, min_frac=0.003):
    """Ground-truth household objects: connected components of ADE classes that map to a household category."""
    h, w = raw.shape
    objs = []
    for rid in np.unique(raw):
        if rid == 0:
            continue
        cat = name_to_household(id2label.get(int(rid) - 1, ""))
        if cat is None:
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats((raw == rid).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area / (h * w) < min_frac:
                continue
            m = lab == i
            wc, fc = og.contact_fractions(m, wall_gt, floor_gt)
            objs.append(dict(label=cat, box=(int(x), int(y), int(x + bw), int(y + bh)), area_frac=float(area / (h * w)),
                             wall_contact=wc, floor_contact=fc,
                             placement=("wall" if wc > fc and wc > 0.2 else "floor" if fc > 0.12 else "free"),
                             mean_bgr=None))
    return objs


def match_detections(pred, gt, thr=0.3):
    used, tp = set(), 0
    for p in sorted(pred, key=lambda o: -o["conf"]):
        best, bj = 0, None
        for j, g in enumerate(gt):
            if j in used or g["label"] != p["label"]:
                continue
            v = box_iou(p["box"], g["box"])
            if v > best:
                best, bj = v, j
        if bj is not None and best >= thr:
            used.add(bj); tp += 1
    fp, fn = len(pred) - tp, len(gt) - tp
    P = tp / (tp + fp) if tp + fp else float("nan"); R = tp / (tp + fn) if tp + fn else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, precision=P, recall=R,
                f1=(2 * P * R / (P + R)) if tp else (0.0 if (pred or gt) else float("nan")))


def error_map(pred, gt):
    out = np.full(gt.shape + (3,), 230, np.uint8)       # RGB
    ok = (pred == gt) & (gt > 0); out[ok] = (60, 180, 75)
    out[(pred != gt) & (pred > 0)] = (220, 60, 50)     # false positive / confusion
    out[(pred != gt) & (gt > 0) & (pred == 0)] = (50, 90, 220)  # missed
    return out


def colour3(m):
    pal = np.array([[217, 217, 217], [51, 115, 217], [242, 153, 38]], np.uint8)
    return pal[m]


def main(a):
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    from train_segformer import remap_annotation
    out = os.path.join(cfg.OUTPUT_DIR, "case_study", a.tag); os.makedirs(out, exist_ok=True)

    raw = None
    if a.image:
        bgr = cv2.imread(a.image); assert bgr is not None, "cannot read image"
        gt3 = cv2.imread(a.gt, 0) if a.gt else None
        if gt3 is not None:
            gt3 = cv2.resize(gt3, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        import ade20k_data
        ade20k_data.download_and_extract()
        ds = ade20k_data.load_split("validation")
        sub, counts = ade20k_data.select_scenes(ds, [a.scene])
        assert len(sub), f"no validation images with scene '{a.scene}'. Available room scenes: see sceneCategories.txt"
        print(f"{len(sub)} '{a.scene}' images; using index {a.index}")
        s = sub[a.index]
        bgr = cv2.cvtColor(np.array(s["image"].convert("RGB")), cv2.COLOR_RGB2BGR)
        raw = np.array(s["annotation"]); gt3 = remap_annotation(raw)
        cv2.imwrite(os.path.join(out, "input.jpg"), bgr)

    src = cfg.FINETUNED_MODEL_DIR if (os.path.isdir(cfg.FINETUNED_MODEL_DIR) and not a.base) else cfg.SEGFORMER_MODEL_NAME
    proc = SegformerImageProcessor.from_pretrained(src)
    model = SegformerForSemanticSegmentation.from_pretrained(src).eval()
    wall, floor, meta = seg.get_segformer_masks(bgr, proc, model, use_fallback=False)
    pred3 = np.zeros(wall.shape, np.uint8); pred3[wall > 0] = 1; pred3[floor > 0] = 2
    report = {"model": src, "image_size": list(bgr.shape[:2]), "inference_s": meta["inference_time"]}

    # ---- 1. segmentation vs ground truth
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if gt3 is not None:
        cm = confusion_3class(pred3, gt3); m = metrics_from_cm(cm)
        report["segmentation"] = dict(metrics=m, confusion_matrix=cm.tolist())
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
        for x, im, t in zip(ax, [rgb, colour3(gt3), colour3(pred3), error_map(pred3, gt3)],
                            ["Image", "Ground truth (wall blue / floor orange)", "Prediction",
                             "Error: green=correct, red=wrong class, blue=missed"]):
            x.imshow(im); x.set_title(t, fontsize=9); x.axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(out, "1_segmentation_gt_vs_pred.png"), dpi=140); plt.close(fig)
        fig, ax = plt.subplots(figsize=(5, 4.5)); norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{norm[i, j] * 100:.1f}%", ha="center", va="center", color="white" if norm[i, j] > .5 else "black")
        ax.set_xticks(range(3)); ax.set_xticklabels(["other", "wall", "floor"]); ax.set_yticks(range(3)); ax.set_yticklabels(["other", "wall", "floor"])
        ax.set_xlabel("predicted"); ax.set_ylabel("ground truth"); fig.tight_layout()
        fig.savefig(os.path.join(out, "1b_confusion_matrix.png"), dpi=140); plt.close(fig)
    else:
        fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
        ax[0].imshow(rgb); ax[1].imshow(colour3(pred3))
        for x in ax: x.axis("off")
        fig.savefig(os.path.join(out, "1_segmentation_pred.png"), dpi=140); plt.close(fig)

    # ---- 2/3. objects + graphs
    net = load_classifier()
    if net is None:
        print("!! models/cifar_household.pt not found — run `python cifar_objects.py` first. Skipping objects/graphs.")
        json.dump(report, open(os.path.join(out, "case_study.json"), "w"), indent=2, default=float); return
    objs, rej, Gw, Gf, sug = og.run_on_image(bgr, wall, floor, net, out, tag="predicted")
    report["objects_predicted"] = [{k: v for k, v in o.items() if k not in ("mask",)} for o in objs]
    report["suggestions"] = sug

    gt_objs = None
    if raw is not None and gt3 is not None:
        try:
            from transformers import AutoConfig
            id2label = {int(k): v for k, v in AutoConfig.from_pretrained(cfg.SEGFORMER_MODEL_NAME).id2label.items()}
            gt_objs = gt_objects_from_ade(raw, id2label, (gt3 == 1).astype(np.uint8) * 255, (gt3 == 2).astype(np.uint8) * 255)
        except Exception as e:
            print("GT objects unavailable:", e)
    if gt_objs is not None:
        det = match_detections(objs, gt_objs)
        pset = {(o["label"], o["placement"]) for o in objs}; gset = {(o["label"], o["placement"]) for o in gt_objs}
        report["detection_vs_gt"] = det
        report["graph_agreement"] = dict(
            jaccard_label_placement=(len(pset & gset) / len(pset | gset)) if (pset | gset) else float("nan"),
            gt_objects=[{k: v for k, v in o.items() if k != "mean_bgr"} for o in gt_objs])
        vis = og.draw_detections(bgr, objs)
        for g in gt_objs:
            cv2.rectangle(vis, g["box"][:2], g["box"][2:], (255, 255, 255), 1)
        cv2.imwrite(os.path.join(out, "2_detections_pred_colour_vs_gt_white.jpg"), vis)
        # ground-truth graphs: GT masks + GT objects (mean colour from the image)
        gtw, gtf = (gt3 == 1).astype(np.uint8) * 255, (gt3 == 2).astype(np.uint8) * 255
        for g in gt_objs:
            x0, y0, x1, y1 = g["box"]; g["mean_bgr"] = [float(v) for v in bgr[y0:y1, x0:x1].reshape(-1, 3).mean(0)]; g["conf"] = 1.0
        GWg, GFg, _ = og.build_graphs(bgr, gtw, gtf, gt_objs)
        og.draw_graph(GWg, "Wall knowledge graph — GROUND TRUTH", os.path.join(out, "3_wall_graph_groundtruth.png"))
        og.draw_graph(GFg, "Floor knowledge graph — GROUND TRUTH", os.path.join(out, "3_floor_graph_groundtruth.png"))

    # ---- 4. redesign with graph suggestions
    wc, fc = sug["wall"][0][0], sug["floor"][0][0]
    designed = render_design(bgr, wall, floor, wc, fc)
    cv2.imwrite(os.path.join(out, "4_redesign.jpg"), np.hstack([bgr, designed]))
    report["redesign"] = dict(wall_colour=wc, floor_texture=fc)

    json.dump(report, open(os.path.join(out, "case_study.json"), "w"), indent=2, default=float)
    md = [f"# Case study: {a.scene if not a.image else a.image}", f"- model: `{src}`"]
    if "segmentation" in report:
        pc = report["segmentation"]["metrics"]["per_class"]
        md += ["", "| Class | IoU | Dice | Precision | Recall |", "|---|---|---|---|---|"]
        md += [f"| {c} | {pc[c]['iou']:.3f} | {pc[c]['dice']:.3f} | {pc[c]['precision']:.3f} | {pc[c]['recall']:.3f} |" for c in ("wall", "floor")]
        md.append(f"\n3-class pixel accuracy: {report['segmentation']['metrics']['overall_pixel_accuracy_3class']:.3f}")
    if "detection_vs_gt" in report:
        d = report["detection_vs_gt"]
        md.append(f"\nObjects vs ground truth (box IoU>=0.3, same class): TP {d['tp']}, FP {d['fp']}, FN {d['fn']}; "
                  f"P {d['precision']:.2f}, R {d['recall']:.2f}, F1 {d['f1']:.2f}")
        md.append(f"Graph agreement (label+placement Jaccard): {report['graph_agreement']['jaccard_label_placement']:.2f}")
    md.append(f"\nGraph-suggested redesign: wall **{wc}**, floor **{fc}**")
    open(os.path.join(out, "case_study.md"), "w").write("\n".join(md))
    print("\n".join(md)); print(f"\nAll files in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--gt")
    ap.add_argument("--scene", default="bedroom"); ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--tag", default="home"); ap.add_argument("--base", action="store_true")
    main(ap.parse_args())
