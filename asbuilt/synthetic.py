"""Synthetic defects made from the real photo using the CAD mask.

* erase_part:  remove a part (inpaint it away), the "missing part" defect
* move_part:   cut a part out and paste it a few pixels away, the "misplaced part" defect

They let us test the inspector on many more cases than the few edited photos
supplied, which is how VizExperts describes training and validating its own
inspection models ("synthetic defect data").
"""
from __future__ import annotations

import cv2
import numpy as np

from .features import Template


def _full_mask(t: Template, shape, shift=(0, 0), grow: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Part mask placed in image coordinates (with shift), grown by `grow` px; returns (crop mask, crop box)."""
    h, w = shape[:2]
    x0, y0, x1, y1 = t.bbox
    m = grow + 4
    bx0, by0 = max(x0 + shift[0] - m, 0), max(y0 + shift[1] - m, 0)
    bx1, by1 = min(x1 + shift[0] + m, w), min(y1 + shift[1] + m, h)
    mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    ox, oy = x0 + shift[0] - bx0, y0 + shift[1] - by0
    reg = t.region
    sy0, sx0 = max(-oy, 0), max(-ox, 0)
    ey, ex = min(reg.shape[0], mask.shape[0] - oy), min(reg.shape[1], mask.shape[1] - ox)
    mask[oy + sy0:oy + ey, ox + sx0:ox + ex] = reg[sy0:ey, sx0:ex] * 255
    if grow > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    return mask, (bx0, by0, bx1, by1)


def erase_part(img: np.ndarray, t: Template, shift=(0, 0), grow: int = 6) -> np.ndarray:
    """Inpaint the part away (only the local crop is processed, so it is fast)."""
    out = img.copy()
    mask, (x0, y0, x1, y1) = _full_mask(t, img.shape, shift, grow)
    pad = 3 * grow + 10
    cx0, cy0 = max(x0 - pad, 0), max(y0 - pad, 0)
    cx1, cy1 = min(x1 + pad, img.shape[1]), min(y1 + pad, img.shape[0])
    big = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
    big[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = mask
    crop = out[cy0:cy1, cx0:cx1]
    out[cy0:cy1, cx0:cx1] = cv2.inpaint(crop, big, max(3, grow), cv2.INPAINT_TELEA)
    return out


def move_part(img: np.ndarray, t: Template, shift=(0, 0), delta=(20, 0), grow: int = 4) -> np.ndarray:
    """Cut the part (as photographed) and paste it `delta` px away; inpaint where it was."""
    mask, (x0, y0, x1, y1) = _full_mask(t, img.shape, shift, grow)
    patch = img[y0:y1, x0:x1].copy()
    out = erase_part(img, t, shift, grow)
    dx, dy = delta
    h, w = img.shape[:2]
    tx0, ty0 = x0 + dx, y0 + dy
    if tx0 < 0 or ty0 < 0 or tx0 + patch.shape[1] > w or ty0 + patch.shape[0] > h:
        raise ValueError("moved part would leave the image")
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.0)[..., None]
    dst = out[ty0:ty0 + patch.shape[0], tx0:tx0 + patch.shape[1]].astype(np.float32)
    out[ty0:ty0 + patch.shape[0], tx0:tx0 + patch.shape[1]] = (soft * patch + (1 - soft) * dst).astype(np.uint8)
    return out
