"""
video_benchmark.py — tests the video claims with numbers.

Question 1: how fast is it on CPU?        -> effective FPS vs frame_skip
Question 2: how much does quality drop    -> mask IoU vs reference as frame_skip
            as frame_skip increases?         grows, for static reuse AND for
                                             optical-flow propagation (temporal.py)

Two sources of frames:
  --video clip.mp4   reference = SegFormer run on EVERY frame (skip=1).
                     Measures degradation caused by skipping; it is not
                     accuracy against ground truth.
  --ade-pan          builds short synthetic "walkthrough" clips by panning a
                     window across ADE20K room images. The ground-truth mask is
                     panned identically, so IoU here is against REAL ground
                     truth. (Synthetic camera motion: translation only, no
                     parallax — state this limitation in the paper.)

USAGE
    python video_benchmark.py --video my_room.mp4 --max-frames 96
    python video_benchmark.py --ade-pan --clips 5 --rooms-only
Outputs: outputs/video_benchmark/video_benchmark.{md,json,png}
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import segmentation as seg
from temporal import MaskPropagator

SKIPS = [1, 2, 4, 8, 16]


def iou(a, b):
    a, b = a > 0, b > 0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def frames_from_video(path, max_frames, max_dim=512):
    cap = cv2.VideoCapture(path)
    out = []
    while len(out) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        s = max_dim / max(f.shape[:2])
        if s < 1:
            f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        out.append(f)
    cap.release()
    return out


def pan_clip(image_bgr, gt3, n_frames=48, win=0.7, size=(384, 288)):
    """Slide a window (win x image size) diagonally across the image."""
    h, w = image_bgr.shape[:2]
    ww, wh = int(w * win), int(h * win)
    frames, gts = [], []
    for t in range(n_frames):
        a = t / max(n_frames - 1, 1)
        x, y = int(a * (w - ww)), int(a * 0.5 * (h - wh))
        f = cv2.resize(image_bgr[y:y + wh, x:x + ww], size, interpolation=cv2.INTER_AREA)
        g = cv2.resize(gt3[y:y + wh, x:x + ww], size, interpolation=cv2.INTER_NEAREST)
        frames.append(f); gts.append(g)
    return frames, gts


def per_frame_segmentation(frames, processor, model):
    walls, floors, times = [], [], []
    for f in frames:
        t0 = time.time()
        w, fl, _ = seg.get_segformer_masks(f, processor, model, use_fallback=False)
        times.append(time.time() - t0)
        walls.append(w); floors.append(fl)
    return walls, floors, float(np.mean(times))


def evaluate_clip(frames, walls, floors, t_seg, ref_wall, ref_floor):
    """ref_* : per-frame reference masks (0/255). Returns rows keyed (mode, skip)."""
    rows = {}
    for mode in ("static", "flow"):
        for skip in SKIPS:
            if skip == 1 and mode == "flow":
                continue
            prop = MaskPropagator(mode)
            iw, ifl, t_prop, keys = [], [], 0.0, 0
            for i, f in enumerate(frames):
                if i % skip == 0:
                    wm, fm = walls[i], floors[i]
                    prop.set_keyframe(f, [wm, fm]); keys += 1
                else:
                    t0 = time.time()
                    wm, fm = prop.propagate(f)
                    t_prop += time.time() - t0
                iw.append(iou(wm, ref_wall[i])); ifl.append(iou(fm, ref_floor[i]))
            n = len(frames)
            rows[(mode, skip)] = dict(
                wall_iou=float(np.nanmean(iw)), floor_iou=float(np.nanmean(ifl)),
                sec_per_frame=(keys * t_seg + t_prop) / n,
            )
            rows[(mode, skip)]["fps"] = 1.0 / rows[(mode, skip)]["sec_per_frame"]
    return rows


def main(a):
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    src = cfg.FINETUNED_MODEL_DIR if (os.path.isdir(cfg.FINETUNED_MODEL_DIR) and not a.base) else cfg.SEGFORMER_MODEL_NAME
    proc = SegformerImageProcessor.from_pretrained(src)
    model = SegformerForSemanticSegmentation.from_pretrained(src).eval()
    print(f"model: {src}   torch threads: {__import__('torch').get_num_threads()}")

    clips = []   # (frames, ref_wall, ref_floor, label)
    if a.ade_pan:
        import ade20k_data
        from evaluate_on_ade20k_val import _load_ade20k_val
        from train_segformer import remap_annotation
        ds = _load_ade20k_val(a.clips, 0.10, False, rooms_only=a.rooms_only)
        for i in range(min(a.clips, len(ds))):
            s = ds[i]
            img = cv2.cvtColor(np.array(s["image"].convert("RGB")), cv2.COLOR_RGB2BGR)
            gt3 = remap_annotation(np.array(s["annotation"]))
            fr, gts = pan_clip(img, gt3, a.max_frames)
            clips.append((fr, [(g == 1).astype(np.uint8) * 255 for g in gts],
                          [(g == 2).astype(np.uint8) * 255 for g in gts], "ground truth"))
    else:
        fr = frames_from_video(a.video, a.max_frames)
        if len(fr) < 8:
            raise SystemExit("video too short / unreadable")
        clips.append((fr, None, None, "per-frame SegFormer reference"))

    agg, ref_kind = {}, clips[0][3]
    for ci, (fr, rw, rf, _) in enumerate(clips):
        print(f"clip {ci + 1}/{len(clips)}: {len(fr)} frames — segmenting every frame once ...")
        W, F_, t_seg = per_frame_segmentation(fr, proc, model)
        rows = evaluate_clip(fr, W, F_, t_seg, rw or W, rf or F_)
        rows["t_seg"] = t_seg
        for k, v in rows.items():
            if k == "t_seg":
                agg.setdefault("t_seg", []).append(v); continue
            agg.setdefault(k, []).append(v)
    out = {}
    for k, v in agg.items():
        if k == "t_seg":
            out["t_seg"] = float(np.mean(v)); continue
        out[f"{k[0]}|{k[1]}"] = {m: float(np.mean([r[m] for r in v])) for m in v[0]}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "video_benchmark.json"), "w"), indent=2)

    md = [f"# Video benchmark ({len(clips)} clip(s), reference = {ref_kind})\n",
          f"Full SegFormer pass: {out['t_seg'] * 1000:.0f} ms/frame -> {1 / out['t_seg']:.1f} FPS if run on every frame "
          f"(on this machine, threads={__import__('torch').get_num_threads()}).\n",
          "| Propagation | frame_skip | Wall IoU | Floor IoU | s/frame | FPS |", "|---|---|---|---|---|---|"]
    for mode in ("static", "flow"):
        for skip in SKIPS:
            r = out.get(f"{mode}|{skip}")
            if r:
                md.append(f"| {mode} | {skip} | {r['wall_iou']:.3f} | {r['floor_iou']:.3f} | {r['sec_per_frame']:.3f} | {r['fps']:.1f} |")
    open(os.path.join(a.out, "video_benchmark.md"), "w").write("\n".join(md))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for mode, c in (("static", "tab:red"), ("flow", "tab:green")):
        ss = [s for s in SKIPS if f"{mode}|{s}" in out]
        ax[0].plot(ss, [(out[f"{mode}|{s}"]["wall_iou"] + out[f"{mode}|{s}"]["floor_iou"]) / 2 for s in ss], "o-", c=c, label=mode)
        ax[1].plot(ss, [out[f"{mode}|{s}"]["fps"] for s in ss], "o-", c=c, label=mode)
    for x in ax:
        x.set_xscale("log", base=2); x.set_xticks(SKIPS); x.set_xticklabels(SKIPS); x.set_xlabel("frame_skip"); x.legend()
    ax[0].set_ylabel("mean(wall, floor) IoU vs reference"); ax[1].set_ylabel("effective FPS")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "video_benchmark.png"), dpi=130)
    print("\n".join(md)); print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video"); ap.add_argument("--ade-pan", action="store_true")
    ap.add_argument("--clips", type=int, default=5); ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--rooms-only", action="store_true"); ap.add_argument("--base", action="store_true")
    ap.add_argument("--out", default=os.path.join(cfg.OUTPUT_DIR, "video_benchmark"))
    a = ap.parse_args()
    if not a.video and not a.ade_pan:
        ap.error("give --video FILE or --ade-pan")
    main(a)
