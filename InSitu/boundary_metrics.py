"""
boundary_metrics.py — boundary-aware segmentation metrics.

Pixel IoU barely changes when a mask edge moves a few pixels, so it cannot
show whether SAM / morphological refinement sharpened edges. These do:

  boundary_f1(pred, gt, tol)  : F-score of boundary pixels within `tol` px
                                (the classic contour-matching measure).
  boundary_iou(pred, gt, d)   : Boundary IoU (Cheng et al., CVPR 2021) —
                                IoU restricted to a band of width d px along
                                each mask's contour.
"""
import cv2
import numpy as np


def _boundary(mask, width=1):
    m = (mask > 0).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    er = cv2.erode(m, k, iterations=width, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (m - er).astype(bool)


def boundary_f1(pred, gt, tol=3):
    pb, gb = _boundary(pred), _boundary(gt)
    if not pb.any() and not gb.any():
        return 1.0
    if not pb.any() or not gb.any():
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    gd = cv2.dilate(gb.astype(np.uint8), k).astype(bool)
    pd = cv2.dilate(pb.astype(np.uint8), k).astype(bool)
    precision = (pb & gd).sum() / pb.sum()
    recall = (gb & pd).sum() / gb.sum()
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def boundary_iou(pred, gt, d=None):
    p, g = (pred > 0), (gt > 0)
    if not p.any() and not g.any():
        return 1.0
    if d is None:
        d = max(1, int(round(0.02 * np.hypot(*pred.shape[:2]))))
    def band(m):
        er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=d,
                       borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        return m & ~er
    pb, gb = band(p), band(g)
    union = (pb | gb).sum()
    return float((pb & gb).sum() / union) if union else 1.0
