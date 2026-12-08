# ============================================================
# In Situ: Design Your Place — Phase 2
# CPU/RAM-optimised, modular build
#
# Install (CPU-only PyTorch):
#   pip install opencv-python streamlit numpy pillow
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
#   pip install transformers
# Optional (boundary refinement, off by default):
#   pip install git+https://github.com/ChaoningZhang/MobileSAM.git
# Optional (video audio re-attachment):
#   install ffmpeg system-wide (apt/choco/brew) — audio is skipped gracefully if absent
#
# Run:
#   streamlit run app.py
# ============================================================

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image

import config as cfg
import segmentation as seg
import texture_mapper as tex
import recommendation as rec
import analytics as an
import evaluation as ev
import video_processor as vid

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(page_title="In Situ: Design Your Place — Phase 2", layout="wide")
st.title("🏠 In Situ: Design Your Place")
st.subheader("AI-Based Interior Design Recommendation System — Phase 2")
st.caption(
    "SegFormer + optional SAM refinement · texture mapping · heuristic AI design "
    "suggestions · analytics dashboard · quantitative evaluation"
)
st.markdown("---")


# ============================================================
# CACHED MODEL LOADERS
# ============================================================

@st.cache_resource(show_spinner="Loading SegFormer model (first run only)…")
def cached_segformer():
    return seg.load_segformer()


@st.cache_resource(show_spinner="Loading MobileSAM (first run only)…")
def cached_sam():
    return seg.load_mobile_sam()


def to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ============================================================
# SIDEBAR — SETTINGS
# ============================================================

with st.sidebar:
    st.header("⚙️ Settings")

    use_sam = st.checkbox(
        "Enable SAM boundary refinement",
        value=cfg.ENABLE_SAM_DEFAULT,
        help="Sharper wall/floor edges. Adds several seconds per frame on CPU — "
             "recommended for still images, not full video.",
    )
    if use_sam and not seg.sam_available():
        st.warning("MobileSAM checkpoint/package not found.")
        if st.button("⬇️ Download MobileSAM checkpoint (~40MB)"):
            with st.spinner("Downloading…"):
                try:
                    seg.download_mobile_sam_checkpoint()
                    st.success("Downloaded — reselect the checkbox above to load it.")
                except Exception as e:
                    st.error(f"Download failed: {e}")

    frame_skip = st.slider(
        "Video: run full segmentation every N frames", 1, 10, cfg.DEFAULT_FRAME_SKIP,
        help="Higher = faster video processing, lower = more accurate per-frame masks.",
    )

    st.markdown("---")
    st.caption(
        "⚠️ Accuracy note: SegFormer alone is typically ~88–92% on interior wall/floor "
        "segmentation; SAM refinement + morphology commonly pushes this to ~93–95%. "
        "A verified 95–96% figure requires fine-tuning on a labeled dataset — measure "
        "your own number in the **Model Evaluation** tab rather than assuming it."
    )

processor, model = cached_segformer()
sam_predictor = cached_sam() if use_sam and seg.sam_available() else None


# ============================================================
# TABS
# ============================================================

tab_studio, tab_ai, tab_compare, tab_eval, tab_obj, tab_about = st.tabs(
    ["🎨 Design Studio", "✨ AI Suggestions", "🔀 Before / After", "📐 Model Evaluation",
     "🕸️ Objects & Graphs", "ℹ️ About Phase 2"]
)


# ------------------------------------------------------------
# TAB 1 — Design Studio (image workflow + video-to-video)
# ------------------------------------------------------------
with tab_studio:
    mode = st.radio("Input type", ["Single frame from video", "Full video-to-video"], horizontal=True)

    uploaded_video = st.file_uploader(
        "📹 Upload empty room video", type=["mp4", "avi", "mov"], key="video_uploader"
    )

    if uploaded_video:
        video_path = os.path.join(cfg.UPLOAD_DIR, uploaded_video.name)
        if not os.path.exists(video_path):
            with open(video_path, "wb") as f:
                f.write(uploaded_video.read())
        st.success("✅ Video uploaded")

        # -------------------- Single frame path --------------------
        if mode == "Single frame from video":
            if st.button("🎞️ Extract Room Frame"):
                cap = cv2.VideoCapture(video_path)
                ok, frame = cap.read()
                cap.release()
                if ok:
                    h, w = frame.shape[:2]
                    if max(h, w) > cfg.MAX_VIDEO:
                        scale = cfg.MAX_VIDEO / max(h, w)
                        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                    st.session_state["frame"] = frame
                    st.session_state["masks_done"] = False
                    st.success(f"✅ Frame extracted — {frame.shape[1]}×{frame.shape[0]}px")
                else:
                    st.error("❌ Could not read a frame from the video.")

            if "frame" in st.session_state:
                frame = st.session_state["frame"]
                c1, c2 = st.columns(2)
                with c1:
                    st.image(to_rgb(frame), caption="Original frame", use_container_width=True)

                if not st.session_state.get("masks_done", False):
                    t0 = time.time()
                    wall_mask, floor_mask, meta = seg.segment_room(
                        frame, processor, model, use_sam=use_sam, sam_predictor=sam_predictor
                    )
                    st.session_state["wall_mask"] = wall_mask
                    st.session_state["floor_mask"] = floor_mask
                    st.session_state["meta"] = meta
                    st.session_state["pipeline_time"] = time.time() - t0
                    st.session_state["masks_done"] = True

                wall_mask = st.session_state["wall_mask"]
                floor_mask = st.session_state["floor_mask"]

                with c2:
                    combined = cv2.merge([np.zeros_like(wall_mask), floor_mask, wall_mask])
                    st.image(combined, caption="Wall (red) / Floor (green) mask", use_container_width=True)

                st.markdown("---")
                st.subheader("🎨 Design options")

                wall_names = list(cfg.WALL_COLORS.keys())
                st.session_state.setdefault("wall_color", wall_names[0])
                wc = st.selectbox("Wall colour", wall_names, index=wall_names.index(st.session_state["wall_color"]))
                st.session_state["wall_color"] = wc

                floor_names = list(cfg.FLOOR_TEXTURES.keys())
                st.session_state.setdefault("floor_texture", floor_names[0])
                ft = st.selectbox("Floor texture", floor_names, index=floor_names.index(st.session_state["floor_texture"]))
                st.session_state["floor_texture"] = ft

                final = tex.render_design(frame, wall_mask, floor_mask, wc, ft)
                st.session_state["final_image"] = final

                st.markdown("---")
                st.subheader("🏡 Final preview")
                st.caption(f"Wall: **{wc}**  ·  Floor: **{ft}**")
                st.image(to_rgb(final), use_container_width=True)

                out_path = os.path.join(cfg.OUTPUT_DIR, "final_output.jpg")
                cv2.imwrite(out_path, final)
                with open(out_path, "rb") as f:
                    st.download_button("⬇️ Download design", f, "interior_design.jpg", "image/jpeg")

                an.render_dashboard(
                    an.compute_frame_metrics(wall_mask, floor_mask, st.session_state["meta"],
                                              st.session_state["pipeline_time"]),
                    title="This frame's metrics",
                )

        # -------------------- Full video-to-video path --------------------
        else:
            wall_names = list(cfg.WALL_COLORS.keys())
            floor_names = list(cfg.FLOOR_TEXTURES.keys())
            wc = st.selectbox("Wall colour", wall_names, key="video_wall")
            ft = st.selectbox("Floor texture", floor_names, key="video_floor")
            attach_audio = st.checkbox("Re-attach original audio (requires ffmpeg)", value=True)

            if st.button("🎬 Render full video"):
                silent_path = os.path.join(cfg.OUTPUT_DIR, "redesigned_silent.mp4")
                final_path = os.path.join(cfg.OUTPUT_DIR, "redesigned_final.mp4")

                progress_bar = st.progress(0.0, text="Processing frames…")

                def _cb(p):
                    progress_bar.progress(p, text=f"Processing frames… {int(p * 100)}%")

                metrics = vid.process_video(
                    video_path, silent_path, wc, ft, processor, model,
                    frame_skip=frame_skip, use_sam=use_sam, sam_predictor=sam_predictor,
                    progress_callback=_cb,
                )
                progress_bar.progress(1.0, text="Done")

                if attach_audio:
                    with st.spinner("Re-attaching audio…"):
                        audio_info = vid.mux_audio(video_path, silent_path, final_path)
                    if not audio_info.get("audio_muxed"):
                        st.info(f"Audio not attached: {audio_info.get('reason')}")
                else:
                    import shutil
                    shutil.copy(silent_path, final_path)

                st.success("✅ Video rendered")
                st.video(final_path)
                with open(final_path, "rb") as f:
                    st.download_button("⬇️ Download redesigned video", f, "redesigned_room.mp4", "video/mp4")

                an.render_dashboard(
                    an.compute_video_metrics(
                        metrics["frame_count"], metrics["processed_frame_count"],
                        metrics["total_time"], metrics["video_fps"],
                    ),
                    title="Video processing metrics",
                )


# ------------------------------------------------------------
# TAB 2 — AI Suggestions (theme detection + variations + recommendations)
# ------------------------------------------------------------
with tab_ai:
    st.write(
        "Analyses the extracted frame's brightness, saturation and wall/floor "
        "coverage, scores it against four design themes, and generates concrete "
        "variations from this project's own colour/texture palette."
    )
    if "frame" not in st.session_state or not st.session_state.get("masks_done"):
        st.info("Extract a frame and run segmentation in the Design Studio tab first.")
    else:
        frame = st.session_state["frame"]
        wall_mask = st.session_state["wall_mask"]
        floor_mask = st.session_state["floor_mask"]

        features = rec.analyze_room(frame, wall_mask, floor_mask)
        theme_name, reason, scores = rec.suggest_theme(features)

        st.subheader(f"Suggested theme: **{theme_name}**")
        st.caption(reason)
        st.bar_chart(scores)

        st.markdown("---")
        st.subheader("Design variations")
        variations = rec.generate_variations(theme_name, n=4)
        cols = st.columns(4)
        for i, v in enumerate(variations):
            rendered = tex.render_design(frame, wall_mask, floor_mask, v["wall_color"], v["floor_texture"])
            with cols[i]:
                st.image(to_rgb(rendered), caption=f"{v['wall_color']} · {v['floor_texture']}", use_container_width=True)

        st.markdown("---")
        st.subheader("Recommendation engine")
        recommendation = rec.recommend(theme_name, features)
        st.write(f"**Furniture:** {recommendation['furniture']}")
        st.write(f"**Lighting:** {recommendation['lighting']}")
        st.caption(recommendation["note"])

        with st.expander("About the diffusion (true generative image) mode"):
            st.write(
                "A GPU/Colab-only path (`recommendation.generate_diffusion_concept`) is "
                "included for anyone who wants true text-to-image concept art layered on "
                "top of this pipeline. It is intentionally not wired into this CPU-focused "
                "UI because a single image can take several minutes on CPU — see the "
                "docstring in recommendation.py for how to call it on a GPU session."
            )


# ------------------------------------------------------------
# TAB 3 — Before / After comparison (Module 9)
# ------------------------------------------------------------
with tab_compare:
    if "frame" not in st.session_state or "final_image" not in st.session_state:
        st.info("Generate a design in the Design Studio tab first.")
    else:
        try:
            from streamlit_image_comparison import image_comparison
            image_comparison(
                img1=to_rgb(st.session_state["frame"]),
                img2=to_rgb(st.session_state["final_image"]),
                label1="Original", label2="Redesigned",
            )
        except ImportError:
            st.caption("Install `streamlit-image-comparison` for a draggable slider. Showing side-by-side instead.")
            c1, c2 = st.columns(2)
            c1.image(to_rgb(st.session_state["frame"]), caption="Original", use_container_width=True)
            c2.image(to_rgb(st.session_state["final_image"]), caption="Redesigned", use_container_width=True)


# ------------------------------------------------------------
# TAB 4 — Model Evaluation (Module 10)
# ------------------------------------------------------------
with tab_eval:
    st.write(
        "Computes Pixel Accuracy, IoU, Dice, Precision, Recall and F1 against your "
        "own labeled ground-truth masks. This is the only tab that can honestly tell "
        "you your model's real accuracy — see `evaluation.py` for how to prepare the "
        f"test set (expected at `{cfg.TEST_SET_DIR}`)."
    )

    pairs_found = ev.load_test_set(cfg.TEST_SET_DIR)
    st.caption(f"Found {len(pairs_found)} labeled image/mask pairs in test_set/.")

    if st.button("▶️ Run evaluation on test_set/"):
        if not pairs_found:
            st.warning(
                "No labeled pairs found. Add images to test_set/images/ and matching "
                "binary masks (wall ∪ floor = 255) to test_set/masks/, then retry."
            )
        else:
            def _segment_fn(image_bgr):
                wm, fm, _ = seg.segment_room(image_bgr, processor, model, use_sam=use_sam, sam_predictor=sam_predictor)
                return cv2.bitwise_or(wm, fm)

            with st.spinner("Evaluating…"):
                results = ev.evaluate_on_test_set(cfg.TEST_SET_DIR, _segment_fn)

            if results is None:
                st.error("Evaluation could not run — check test_set/ contents.")
            else:
                st.success(f"Evaluated on {results['n']} labeled images")
                an.render_dashboard(
                    {k: round(v, 4) for k, v in results["averages"].items()},
                    title="Average accuracy metrics",
                )
                st.dataframe(results["per_image"])

    # ---- ADE20K evaluation report (generated by evaluation_report.py) ----
    st.markdown("---")
    st.subheader("📈 ADE20K evaluation report")
    report_dir = os.path.join(cfg.OUTPUT_DIR, "report")
    report_figs = [
        ("metrics_comparison.png", "Base vs fine-tuned metrics"),
        ("confusion_matrix_base.png", "Confusion matrix — base model"),
        ("confusion_matrix_finetuned.png", "Confusion matrix — fine-tuned model"),
        ("precision_recall.png", "Precision vs recall"),
        ("per_image_iou_distribution.png", "Per-image IoU distribution"),
        ("per_image_iou_scatter.png", "Base vs fine-tuned IoU, per image"),
        ("training_curves.png", "Training curves"),
        ("qualitative_comparison.png", "Ground truth vs predictions"),
    ]
    available = [(f, c) for f, c in report_figs if os.path.exists(os.path.join(report_dir, f))]
    if not available:
        st.info(
            "No report generated yet. Run `python evaluation_report.py --n 200 --model both` "
            "in the project folder; the figures will appear here."
        )
    else:
        md_path = os.path.join(report_dir, "report.md")
        if os.path.exists(md_path):
            with open(md_path, encoding="utf-8") as fh:
                st.markdown(fh.read())
        for fname, caption in available:
            st.image(os.path.join(report_dir, fname), caption=caption, use_container_width=True)


# ------------------------------------------------------------
# TAB — Objects & knowledge graphs (CIFAR-100 classifier on segmentation proposals)
# ------------------------------------------------------------
with tab_obj:
    st.subheader("Objects and wall / floor knowledge graphs")
    st.caption("Region proposals come from the segmentation masks; each is classified by a CIFAR-100 "
               "household-object CNN (32x32 crops). Placement (wall vs floor) is computed from pixel "
               "geometry. Scores are heuristics, not probabilities.")
    import object_graph as og
    from cifar_objects import load_classifier
    cnet = load_classifier()
    if cnet is None:
        st.warning("Train the object classifier first:  `python cifar_objects.py --epochs 40`")
    up = st.file_uploader("Room photo", type=["jpg", "jpeg", "png"], key="obj_up")
    if up is not None and cnet is not None:
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        wm, fm, _ = seg.segment_room(img, processor, model)
        objs, rej = og.detect_objects(img, wm, fm, cnet)
        Gw, Gf, sug = og.build_graphs(img, wm, fm, objs)
        st.image(to_rgb(og.draw_detections(img, objs)), caption=f"{len(objs)} objects kept, {len(rej)} proposals rejected",
                 use_container_width=True)
        import tempfile
        c1, c2 = st.columns(2)
        for col, G, title in ((c1, Gw, "Wall knowledge graph"), (c2, Gf, "Floor knowledge graph")):
            tmp = os.path.join(tempfile.gettempdir(), title.split()[0] + "_kg.png")
            og.draw_graph(G, title, tmp); col.image(tmp, use_container_width=True)
        wc, ft = sug["wall"][0][0], sug["floor"][0][0]
        st.success(f"Graph-suggested design: wall **{wc}**, floor **{ft}**")
        st.image(to_rgb(np.hstack([img, tex.render_design(img, wm, fm, wc, ft)])), caption="Original | redesigned",
                 use_container_width=True)


# ------------------------------------------------------------
# TAB 5 — About / architecture / honesty notes
# ------------------------------------------------------------
with tab_about:
    st.markdown(
        """
### Phase 2 architecture
```
Room Video / Frame
      │
      ▼
Frame Extraction  (video: every frame, capped at 720p)
      │
      ▼
SegFormer Semantic Segmentation   (Module 1/2)
      │
      ▼
Morphological Refinement          (Module 3 — close, open, fill, dilate)
      │
      ▼
Optional SAM Boundary Refinement  (Module 2 — off by default, CPU cost)
      │
      ▼
Wall Mask + Floor Mask
      │
      ▼
Texture Mapping                   (Module 4 — procedural or real image)
      │
      ▼
Heuristic AI Design Suggestion    (Module 5/6/7 — theme + variations + recs)
      │
      ▼
Video Reconstruction              (Module 1/9 — FPS + audio preserved)
      │
      ▼
Analytics Dashboard                (Module 8 — this run's measured stats)
      │
      ▼
Model Evaluation                  (Module 10 — IoU/Dice/etc. vs ground truth)
```

### What makes this different from a typical "AI room painter" student project
- **Full video-to-video**, not a single processed frame, with FPS/audio preserved.
- **Two-stage segmentation** (SegFormer + optional SAM) with classical morphological
  cleanup in between — most similar projects stop at one segmentation pass.
- **Quantitative, ground-truth-based evaluation module** (IoU/Dice/Precision/Recall/F1),
  rather than only showing before/after images.
- **Transparent, explainable "AI suggestion" engine** driven by measured room features
  (brightness, saturation, coverage) rather than an unexplainable black box — this is
  easier to defend in a viva than "the model decided."
- **Runs entirely on CPU** with documented, honest performance tradeoffs, instead of
  assuming GPU access.

### Honesty on accuracy
Do not quote 95–96% in your report unless the **Model Evaluation** tab has produced
that number on your own labeled test set. Report what SegFormer-only gives you, then
what SAM + morphology adds, as two measured rows — that comparison is itself a
legitimate contribution and is easy to defend with numbers to back it up.
        """
    )
