"""
temporal.py — mask propagation between keyframes in video.

static : reuse the last keyframe mask unchanged (the Phase-2 baseline).
flow   : warp the keyframe mask to the current frame with dense Farneback
         optical flow (computed current->keyframe, applied as a backward
         remap). Costs a few ms per frame at 1/2 resolution — far cheaper
         than a SegFormer pass — and follows camera motion.
"""
import cv2
import numpy as np


def _gray_small(frame, scale=0.5):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class MaskPropagator:
    def __init__(self, mode="flow", scale=0.5):
        assert mode in ("static", "flow")
        self.mode, self.scale = mode, scale
        self.key_gray = None
        self.masks = None

    def set_keyframe(self, frame, masks):
        """masks: list of uint8 masks (0/255) predicted on `frame`."""
        self.masks = [m.copy() for m in masks]
        self.key_gray = _gray_small(frame, self.scale) if self.mode == "flow" else None

    def propagate(self, frame):
        if self.mode == "static":
            return [m.copy() for m in self.masks]
        h, w = frame.shape[:2]
        cur = _gray_small(frame, self.scale)
        flow = cv2.calcOpticalFlowFarneback(cur, self.key_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / self.scale
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx, my = gx + flow[..., 0], gy + flow[..., 1]
        return [cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for m in self.masks]
