"""
evaluation_report.py — full evaluation of the wall/floor segmentation model
against ADE20K ground truth.

Everything here is computed from the model's actual predictions. Nothing is
hardcoded, floored or "targeted" — if the model scores 0.62 you get 0.62.

OUTPUTS (written to outputs/report/):
  confusion_matrix_<model>.png    3-class confusion matrix (other / wall / floor),
                                  row-normalised, with raw pixel counts
  metrics_comparison.png          grouped bars: IoU, Dice, precision, recall,
                                  binary pixel accuracy, per class, per model
  precision_recall.png            precision-vs-recall relation per class/model
  per_image_iou_distribution.png  box plots of per-image IoU
  per_image_iou_scatter.png       relation graph: base IoU vs fine-tuned IoU per
                                  image (points above the diagonal = fine-tuned won)
  training_curves.png             loss / validation IoU / precision & recall per
                                  epoch, from training_report.json (if available)
  qualitative_comparison.png      image | ground truth | prediction | error map
  report_metrics.json             every number above, machine readable
  report.md                       summary tables

NOTE ON NUMBERS: this script reports pooled-pixel metrics (all pixels of all
images counted together, derived from the confusion matrix) AND per-image mean
IoU. evaluate_on_ade20k_val.py reports per-image means only, so IoU/Dice there
can differ slightly from the pooled values here. Both are legitimate; state
which one you are quoting in your report.

USAGE:
    python evaluation_report.py --n 200 --model both
    python evaluation_report.py --n 200 --model both --raw        # no geometric fallback
    python evaluation_report.py --model finetuned --history outputs/training_history_v2.json
"""

import argparse
import json
import os

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config as cfg
import segmentation as seg
from train_segformer import remap_annotation

CLASS_NAMES = ["other", "wall", "floor"]
CLASS_COLORS = np.array([[217, 217, 217], [51, 115, 217], [242, 153, 38]], dtype=np.uint8)  # RGB
MODEL_COLORS = {"base": "#7f7f7f", "finetuned": "#1f77b4"}
MODEL_TITLES = {"base": "Base pretrained", "finetuned": "Fine-tuned"}


# ============================================================
# Metrics (pure numpy — no model needed)
# ============================================================

def confusion_3class(pred3, gt3):
    """3x3 confusion matrix, rows = ground truth, cols = prediction."""
    idx = gt3.astype(np.int64).ravel() * 3 + pred3.astype(np.int64).ravel()
    return np.bincount(idx, minlength=9).reshape(3, 3)


def _div(a, b):
    return float(a / b) if b > 0 else float("nan")


def metrics_from_cm(cm):
    cm = cm.astype(np.float64)
    total = cm.sum()
    per_class = {}
    for c, name in enumerate(CLASS_NAMES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        per_class[name] = {
            "iou": _div(tp, tp + fp + fn),
            "dice": _div(2 * tp, 2 * tp + fp + fn),
            "precision": _div(tp, tp + fp),
            "recall": _div(tp, tp + fn),
            "f1": _div(2 * tp, 2 * tp + fp + fn),
            "binary_pixel_accuracy": _div(tp + tn, total),  # one-vs-rest, matches evaluate_on_ade20k_val.py
        }
    wf = [per_class["wall"]["iou"], per_class["floor"]["iou"]]
    return {
        "per_class": per_class,
        "overall_pixel_accuracy_3class": _div(np.trace(cm), total),
        "mIoU_wall_floor": float(np.nanmean(wf)),
        "mIoU_all3": float(np.nanmean([per_class[n]["iou"] for n in CLASS_NAMES])),
    }


def binary_iou(pred_bool, gt_bool):
    """Per-image IoU; NaN when the class is absent from the ground truth
    (so images without any floor don't distort the floor distribution)."""
    if gt_bool.sum() == 0:
        return float("nan")
    union = np.logical_or(pred_bool, gt_bool).sum()
    return float(np.logical_and(pred_bool, gt_bool).sum() / union)


# ============================================================
# Running a model over the evaluation set
# ============================================================

def _small(arr, interp, max_side=384):
    h, w = arr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        arr = cv2.resize(arr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=interp)
    return arr


def run_model(label, predict_fn, ds, qual_idx, qual_store):
    """predict_fn(image_bgr) -> (pred3 uint8 HxW with 0/1/2, meta dict)."""
    cm = np.zeros((3, 3), dtype=np.int64)
    iou_wall, iou_floor = [], []
    wall_fb = floor_fb = 0
    qual_idx = set(int(i) for i in qual_idx)

    for i in range(len(ds)):
        sample = ds[i]
        image_rgb = np.array(sample["image"].convert("RGB"))
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        gt3 = remap_annotation(np.array(sample["annotation"]))

        pred3, meta = predict_fn(image_bgr)
        if pred3.shape != gt3.shape:
            pred3 = cv2.resize(pred3, (gt3.shape[1], gt3.shape[0]), interpolation=cv2.INTER_NEAREST)

        cm += confusion_3class(pred3, gt3)
        iou_wall.append(binary_iou(pred3 == 1, gt3 == 1))
        iou_floor.append(binary_iou(pred3 == 2, gt3 == 2))
        wall_fb += int(meta.get("wall_fallback", False))
        floor_fb += int(meta.get("floor_fallback", False))

        if i in qual_idx:
            entry = qual_store.setdefault(i, {})
            entry["image"] = _small(image_rgb, cv2.INTER_AREA)
            entry["gt"] = _small(gt3.astype(np.uint8), cv2.INTER_NEAREST)
            entry["pred_" + label] = _small(pred3.astype(np.uint8), cv2.INTER_NEAREST)

        if (i + 1) % 25 == 0 or i + 1 == len(ds):
            print(f"  [{label}] {i + 1}/{len(ds)} images")

    n = len(ds)
    res = metrics_from_cm(cm)
    res.update({
        "confusion_matrix": cm.tolist(),
        "n_images": n,
        "per_image_iou": {"wall": iou_wall, "floor": iou_floor},
        "per_image_mean_iou": {
            "wall": float(np.nanmean(iou_wall)) if np.isfinite(iou_wall).any() else float("nan"),
            "floor": float(np.nanmean(iou_floor)) if np.isfinite(iou_floor).any() else float("nan"),
        },
        "fallback_rate": {"wall": wall_fb / n, "floor": floor_fb / n},
    })
    return res


def make_predict_fn(source, use_fallback):
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    processor = SegformerImageProcessor.from_pretrained(source)
    model = SegformerForSemanticSegmentation.from_pretrained(source)
    model.eval()

    def fn(image_bgr):
        wall, floor, meta = seg.get_segformer_masks(
            image_bgr, processor, model, use_fallback=use_fallback)
        pred3 = np.zeros(wall.shape, dtype=np.uint8)
        pred3[wall == 255] = 1
        pred3[floor == 255] = 2      # floor wins where fallback rectangles overlap
        return pred3, meta
    return fn


# ============================================================
# Plots
# ============================================================

def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def plot_confusion(cm, title, path):
    cm = np.array(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{norm[i, j] * 100:.1f}%\n({cm[i, j]:,})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(3)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth (ADE20K)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Fraction of ground-truth class")
    _save(fig, path)


def plot_metric_bars(results, path):
    metrics = [("iou", "IoU"), ("dice", "Dice"), ("precision", "Precision"),
               ("recall", "Recall"), ("binary_pixel_accuracy", "Pixel acc.")]
    labels = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    width = 0.8 / len(labels)
    x = np.arange(len(metrics))
    for ax, cls in zip(axes, ["wall", "floor"]):
        for k, lab in enumerate(labels):
            vals = [results[lab]["per_class"][cls][m] for m, _ in metrics]
            bars = ax.bar(x + k * width - 0.4 + width / 2, vals, width,
                          label=MODEL_TITLES.get(lab, lab), color=MODEL_COLORS.get(lab))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                        ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([n for _, n in metrics])
        ax.set_ylim(0, 1.08); ax.set_title(f"{cls.capitalize()} class")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Score (pooled over all pixels)")
    axes[0].legend(loc="lower left")
    _save(fig, path)


def plot_precision_recall(results, path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    markers = {"wall": "o", "floor": "s"}
    for lab, r in results.items():
        for cls in ["wall", "floor"]:
            p, rc = r["per_class"][cls]["precision"], r["per_class"][cls]["recall"]
            ax.scatter(rc, p, s=120, marker=markers[cls], color=MODEL_COLORS.get(lab),
                       edgecolor="black", label=f"{MODEL_TITLES.get(lab, lab)} — {cls}")
            ax.annotate(f"{MODEL_TITLES.get(lab, lab)}\n{cls}", (rc, p),
                        textcoords="offset points", xytext=(6, 6), fontsize=7)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.plot([0, 1], [0, 1], "k:", alpha=0.3)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_title("Precision vs recall (up/left = more conservative, right = more complete)")
    ax.legend(fontsize=7, loc="lower left")
    _save(fig, path)


def plot_iou_distribution(results, path):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    data, ticks, colors = [], [], []
    for cls in ["wall", "floor"]:
        for lab, r in results.items():
            v = np.array(r["per_image_iou"][cls], dtype=float)
            data.append(v[np.isfinite(v)])
            ticks.append(f"{cls}\n{MODEL_TITLES.get(lab, lab)}")
            colors.append(MODEL_COLORS.get(lab))
    bp = ax.boxplot(data, patch_artist=True, showmeans=True, labels=ticks)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_ylabel("Per-image IoU"); ax.set_ylim(0, 1.02)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_title("Per-image IoU distribution (triangle = mean; images lacking the class excluded)")
    _save(fig, path)


def plot_iou_scatter(results, path):
    if "base" not in results or "finetuned" not in results:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, cls in zip(axes, ["wall", "floor"]):
        b = np.array(results["base"]["per_image_iou"][cls], dtype=float)
        f = np.array(results["finetuned"]["per_image_iou"][cls], dtype=float)
        ok = np.isfinite(b) & np.isfinite(f)
        b, f = b[ok], f[ok]
        ax.scatter(b, f, s=18, alpha=0.6, color="#1f77b4")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        wins, losses = int((f > b + 1e-9).sum()), int((f < b - 1e-9).sum())
        ax.set_title(f"{cls.capitalize()}: fine-tuned better on {wins}, worse on {losses} of {len(b)} images")
        ax.set_xlabel("Base model IoU (per image)")
        ax.set_ylabel("Fine-tuned model IoU (per image)")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.grid(linestyle="--", alpha=0.4)
    fig.suptitle("Relation between base and fine-tuned per-image IoU (above diagonal = fine-tuned wins)")
    _save(fig, path)


def load_history(path):
    """Accepts a list of epoch dicts (training_report.json from the resumable
    checkpoint folder) or a dict containing a 'history' list."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("history")
    if isinstance(data, list) and data and "val_metrics" in data[0]:
        return data
    return None


def plot_training_curves(history, path):
    ep = [e["epoch"] for e in history]
    loss = [e["train_loss"] for e in history]
    wall_iou = [e["val_metrics"]["wall"]["iou"] for e in history]
    floor_iou = [e["val_metrics"]["floor"]["iou"] for e in history]
    mean_iou = [(a + b) / 2 for a, b in zip(wall_iou, floor_iou)]
    best_i = int(np.argmax(mean_iou))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(ep, loss, "o-", color="crimson")
    axes[0].set_title("Training loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")

    axes[1].plot(ep, wall_iou, "o-", label="wall")
    axes[1].plot(ep, floor_iou, "s-", label="floor")
    axes[1].plot(ep, mean_iou, "k--", label="mean")
    axes[1].axvline(ep[best_i], color="green", linestyle=":", label=f"best epoch {ep[best_i]}")
    axes[1].set_title("Validation IoU per epoch"); axes[1].set_xlabel("Epoch"); axes[1].legend()

    for cls, ls in (("wall", "-"), ("floor", "--")):
        axes[2].plot(ep, [e["val_metrics"][cls]["precision"] for e in history], ls, marker="o",
                     label=f"{cls} precision")
        axes[2].plot(ep, [e["val_metrics"][cls]["recall"] for e in history], ls, marker="s",
                     label=f"{cls} recall")
    axes[2].set_title("Validation precision / recall per epoch"); axes[2].set_xlabel("Epoch")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(linestyle="--", alpha=0.4)
    _save(fig, path)
    return {"best_epoch": ep[best_i], "best_mean_iou": mean_iou[best_i],
            "final_epoch": ep[-1], "final_mean_iou": mean_iou[-1]}


def _colorize(cls_map):
    return CLASS_COLORS[cls_map]


def _error_map(pred, gt):
    out = np.full(pred.shape + (3,), 235, dtype=np.uint8)
    out[pred != gt] = (220, 40, 40)
    return out


def plot_qualitative(qual_store, labels, path):
    idxs = sorted(qual_store.keys())
    if not idxs:
        return
    cols = 2 + 2 * len(labels)
    fig, axes = plt.subplots(len(idxs), cols, figsize=(3.0 * cols, 2.6 * len(idxs)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idxs):
        e = qual_store[i]
        gt = e["gt"]
        panels = [(e["image"], "Image"), (_colorize(gt), "Ground truth")]
        for lab in labels:
            p = e["pred_" + lab]
            if p.shape != gt.shape:
                p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
            err = float((p != gt).mean() * 100)
            panels.append((_colorize(p), f"{MODEL_TITLES.get(lab, lab)} prediction"))
            panels.append((_error_map(p, gt), f"{MODEL_TITLES.get(lab, lab)} errors ({err:.1f}% px)"))
        for c, (img, title) in enumerate(panels):
            axes[r, c].imshow(img)
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            axes[r, c].set_title(title, fontsize=8)
    handles = [Patch(color=CLASS_COLORS[k] / 255, label=CLASS_NAMES[k]) for k in range(3)]
    handles.append(Patch(color=(220 / 255, 40 / 255, 40 / 255), label="misclassified pixel"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9)
    fig.subplots_adjust(bottom=0.04)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


# ============================================================
# Summary files
# ============================================================

def write_outputs(results, history_summary, out_dir, args):
    slim = {}
    for lab, r in results.items():
        slim[lab] = {k: v for k, v in r.items() if k != "per_image_iou"}
    payload = {"settings": {"n_images_requested": args.n, "raw_no_fallback": args.raw,
                            "filtered_to_wall_floor_scenes": not args.no_filter},
               "results": slim, "training_history_summary": history_summary}
    with open(os.path.join(out_dir, "report_metrics.json"), "w") as f:
        json.dump(payload, f, indent=2)

    lines = ["# Evaluation report", "",
             f"- Images evaluated: {next(iter(results.values()))['n_images']} "
             f"({'unfiltered' if args.no_filter else 'ADE20K validation scenes containing wall/floor'})",
             f"- Geometric fallback: {'OFF (raw model output)' if args.raw else 'ON (as in the app)'}",
             "- Metrics below are pooled over all pixels; per-image mean IoU is listed separately.", ""]
    for cls in ["wall", "floor"]:
        lines += [f"## {cls.capitalize()}", "",
                  "| Model | IoU | Dice | Precision | Recall | Pixel acc. | Mean per-image IoU |",
                  "|---|---|---|---|---|---|---|"]
        for lab, r in results.items():
            m = r["per_class"][cls]
            lines.append(f"| {MODEL_TITLES.get(lab, lab)} | {m['iou']:.3f} | {m['dice']:.3f} | "
                         f"{m['precision']:.3f} | {m['recall']:.3f} | {m['binary_pixel_accuracy']:.3f} | "
                         f"{r['per_image_mean_iou'][cls]:.3f} |")
        lines.append("")
    lines += ["## Overall", "", "| Model | 3-class pixel acc. | mIoU (wall, floor) | mIoU (all 3) | Fallback rate wall/floor |",
              "|---|---|---|---|---|"]
    for lab, r in results.items():
        fb = r["fallback_rate"]
        lines.append(f"| {MODEL_TITLES.get(lab, lab)} | {r['overall_pixel_accuracy_3class']:.3f} | "
                     f"{r['mIoU_wall_floor']:.3f} | {r['mIoU_all3']:.3f} | "
                     f"{fb['wall'] * 100:.0f}% / {fb['floor'] * 100:.0f}% |")
    if history_summary:
        lines += ["", "## Training history", "",
                  f"- Best epoch: {history_summary['best_epoch']} (mean val IoU {history_summary['best_mean_iou']:.3f})",
                  f"- Final epoch: {history_summary['final_epoch']} (mean val IoU {history_summary['final_mean_iou']:.3f})"]
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  saved {os.path.join(out_dir, 'report.md')} and report_metrics.json")


def generate_report(results, qual_store, out_dir, history_path, args):
    os.makedirs(out_dir, exist_ok=True)
    for lab, r in results.items():
        plot_confusion(r["confusion_matrix"], f"Confusion matrix — {MODEL_TITLES.get(lab, lab)}",
                       os.path.join(out_dir, f"confusion_matrix_{lab}.png"))
    plot_metric_bars(results, os.path.join(out_dir, "metrics_comparison.png"))
    plot_precision_recall(results, os.path.join(out_dir, "precision_recall.png"))
    plot_iou_distribution(results, os.path.join(out_dir, "per_image_iou_distribution.png"))
    plot_iou_scatter(results, os.path.join(out_dir, "per_image_iou_scatter.png"))
    plot_qualitative(qual_store, list(results.keys()), os.path.join(out_dir, "qualitative_comparison.png"))

    history = load_history(history_path)
    history_summary = None
    if history:
        history_summary = plot_training_curves(history, os.path.join(out_dir, "training_curves.png"))
    else:
        print(f"  (no per-epoch history found at {history_path} — skipping training_curves.png)")
    write_outputs(results, history_summary, out_dir, args)


# ============================================================
# CLI
# ============================================================

def main(args):
    from evaluate_on_ade20k_val import _load_ade20k_val

    ds = _load_ade20k_val(args.n, args.min_relevant_frac, args.no_filter,
                          rooms_only=args.rooms_only)
    print(f"Evaluating on {len(ds)} images ({'unfiltered' if args.no_filter else 'wall/floor scenes only'}), "
          f"fallback {'OFF' if args.raw else 'ON'}")
    qual_idx = np.unique(np.linspace(0, len(ds) - 1, min(args.k, len(ds))).astype(int))
    qual_store = {}
    results = {}

    if args.model in ("base", "both"):
        print("\nBase pretrained model")
        fn = make_predict_fn(cfg.SEGFORMER_MODEL_NAME, use_fallback=not args.raw)
        results["base"] = run_model("base", fn, ds, qual_idx, qual_store)

    if args.model in ("finetuned", "both"):
        if not os.path.isdir(cfg.FINETUNED_MODEL_DIR):
            print(f"\nNo fine-tuned checkpoint at {cfg.FINETUNED_MODEL_DIR} — skipping.")
        else:
            print("\nFine-tuned model")
            fn = make_predict_fn(cfg.FINETUNED_MODEL_DIR, use_fallback=not args.raw)
            results["finetuned"] = run_model("finetuned", fn, ds, qual_idx, qual_store)

    if not results:
        raise SystemExit("Nothing to evaluate.")

    history_path = args.history or os.path.join(cfg.FINETUNED_MODEL_DIR, "training_report.json")
    print("\nWriting report")
    generate_report(results, qual_store, args.out, history_path, args)
    print(f"\nDone. Open {args.out} to view the figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--model", choices=["base", "finetuned", "both"], default="both")
    parser.add_argument("--k", type=int, default=6, help="Number of images in the qualitative figure")
    parser.add_argument("--raw", action="store_true",
                        help="Disable the geometric fallback to measure raw model output")
    parser.add_argument("--history", type=str, default=None,
                        help="Path to a per-epoch training_report.json (list of epochs) for the training curves")
    parser.add_argument("--min-relevant-frac", type=float, default=0.03)
    parser.add_argument("--no-filter", action="store_true")
    parser.add_argument("--rooms-only", action="store_true",
                        help="Keep only indoor room scenes (bedroom, living room, kitchen...) via sceneCategories.txt")
    parser.add_argument("--out", type=str, default=os.path.join(cfg.OUTPUT_DIR, "report"))
    main(parser.parse_args())
