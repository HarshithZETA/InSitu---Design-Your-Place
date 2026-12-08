"""
analytics.py — Phase 2 (Module 8)

Computes and renders the "measured, this run" metrics: timing, area
coverage, model confidence, FPS for video. These are honest, directly
measured numbers — distinct from evaluation.py, which computes accuracy
metrics (IoU/Dice/etc.) against labeled ground truth.
"""

import time
import numpy as np
import streamlit as st


def compute_frame_metrics(wall_mask, floor_mask, meta, total_pipeline_time):
    h, w = wall_mask.shape
    total = h * w
    return {
        "Wall area %": round(float(np.sum(wall_mask == 255)) / total * 100, 2),
        "Floor area %": round(float(np.sum(floor_mask == 255)) / total * 100, 2),
        "Segmentation confidence": round(meta.get("confidence", 0.0), 3),
        "SegFormer inference time (s)": round(meta.get("inference_time", 0.0), 3),
        "Total pipeline time (s)": round(total_pipeline_time, 3),
        "SAM applied": meta.get("sam_applied", False),
        "Wall fallback used": meta.get("wall_fallback", False),
        "Floor fallback used": meta.get("floor_fallback", False),
    }


def compute_video_metrics(frame_count, processed_frame_count, total_time, video_fps):
    return {
        "Frames total": frame_count,
        "Frames actually segmented": processed_frame_count,
        "Frames mask-propagated": frame_count - processed_frame_count,
        "Total processing time (s)": round(total_time, 2),
        "Effective processing FPS": round(frame_count / total_time, 2) if total_time > 0 else 0,
        "Source video FPS": round(video_fps, 2),
    }


def render_dashboard(metrics: dict, title="Analytics"):
    st.subheader(f"📊 {title}")
    cols = st.columns(min(4, len(metrics)) or 1)
    for i, (label, value) in enumerate(metrics.items()):
        with cols[i % len(cols)]:
            if isinstance(value, bool):
                st.metric(label, "Yes" if value else "No")
            else:
                st.metric(label, value)


class Timer:
    """Small context-manager stopwatch used across the pipeline."""
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self.t0
