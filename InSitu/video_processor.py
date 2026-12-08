"""
video_processor.py — Phase 2 (Module 1 + 9)

Full video-to-video rendering: every frame is redesigned (not just the
first, as in Phase 1), FPS is preserved, and the original audio track is
re-attached to the output if ffmpeg is available on the system.

CPU reality check: SegFormer on every single frame of a video is slow.
The practical trick used here — and used by most real-time video effects
pipelines — is to run full segmentation every `frame_skip` frames and
propagate that mask to the frames in between. Motion between nearby frames
in a slow room walkthrough is small, so this looks smooth in practice while
cutting inference cost by ~frame_skip times.
"""

import os
import shutil
import subprocess
import time

import cv2
import numpy as np

import config as cfg
from segmentation import segment_room
from texture_mapper import render_design
from temporal import MaskPropagator


def _ffmpeg_available():
    return shutil.which("ffmpeg") is not None


def process_video(
    input_path,
    output_path,
    wall_color,
    floor_texture,
    processor,
    model,
    frame_skip=None,
    use_sam=False,
    sam_predictor=None,
    max_dim=None,
    progress_callback=None,
    propagate="static",
):
    """Processes the full video and writes a redesigned version to
    output_path (video only). Returns a metrics dict — see analytics.py's
    compute_video_metrics for the shape. Caller is responsible for calling
    mux_audio() afterwards if audio is wanted."""
    frame_skip = frame_skip or cfg.DEFAULT_FRAME_SKIP
    max_dim = max_dim or cfg.MAX_VIDEO

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frame_count_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    processed_frames = 0
    frame_idx = 0
    last_wall_mask = last_floor_mask = None
    prop = MaskPropagator(propagate)
    t_start = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h, w = frame.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        if writer is None:
            h2, w2 = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w2, h2))

        run_full_segmentation = (frame_idx % frame_skip == 0) or (last_wall_mask is None)

        if run_full_segmentation:
            wall_mask, floor_mask, _meta = segment_room(
                frame, processor, model, use_sam=use_sam, sam_predictor=sam_predictor
            )
            last_wall_mask, last_floor_mask = wall_mask, floor_mask
            prop.set_keyframe(frame, [wall_mask, floor_mask])
            processed_frames += 1
        else:
            wall_mask, floor_mask = prop.propagate(frame)

        final = render_design(frame, wall_mask, floor_mask, wall_color, floor_texture)
        writer.write(final)

        frame_idx += 1
        if progress_callback is not None and frame_count_total > 0:
            progress_callback(min(frame_idx / frame_count_total, 1.0))

    cap.release()
    if writer is not None:
        writer.release()

    total_time = time.time() - t_start
    return {
        "frame_count": frame_idx,
        "processed_frame_count": processed_frames,
        "total_time": total_time,
        "video_fps": fps,
    }


def mux_audio(original_video_path, silent_output_path, final_output_path):
    """Copies the audio track from the original video onto the newly
    rendered (silent) output using ffmpeg, if ffmpeg is installed. If not,
    copies the silent video through unchanged and reports that audio was
    skipped — this must never raise, since audio is a nice-to-have."""
    if not _ffmpeg_available():
        shutil.copy(silent_output_path, final_output_path)
        return {"audio_muxed": False, "reason": "ffmpeg not found on this system"}

    cmd = [
        "ffmpeg", "-y",
        "-i", silent_output_path,
        "-i", original_video_path,
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        final_output_path,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return {"audio_muxed": True}
    except subprocess.CalledProcessError as e:
        shutil.copy(silent_output_path, final_output_path)
        return {"audio_muxed": False, "reason": e.stderr.decode(errors="ignore")[:300]}
