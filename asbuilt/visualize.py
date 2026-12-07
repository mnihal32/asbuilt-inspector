"""Images and vector overlays for the report.

Photos are embedded as compressed JPEG; part outlines are SVG paths drawn on top,
which keeps the PDF small and sharp and gives the HTML version hover labels.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np

from .features import Template


@dataclass
class View:
    """A crop of the image shown at a given display width."""
    x0: int
    y0: int
    x1: int
    y1: int
    width: int  # display / encoded width in px

    @property
    def k(self) -> float:
        return self.width / (self.x1 - self.x0)

    @property
    def height(self) -> int:
        return int(round((self.y1 - self.y0) * self.k))


def object_view(labels: np.ndarray, width: int, margin: float = 0.06) -> View:
    ys, xs = np.nonzero(labels > 0)
    h, w = labels.shape
    if ys.size == 0:
        return View(0, 0, w, h, width)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    return View(max(int(x0) - mx, 0), max(int(y0) - my, 0), min(int(x1) + mx, w), min(int(y1) + my, h), width)


def jpeg_uri(img: np.ndarray, view: View, quality: int = 72, shift=(0, 0)) -> str:
    h, w = img.shape[:2]
    x0, y0 = view.x0 + shift[0], view.y0 + shift[1]
    x1, y1 = view.x1 + shift[0], view.y1 + shift[1]
    pad = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    small = cv2.resize(pad, (view.width, view.height), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def part_path(t: Template, view: View, shift=(0, 0), tol: float = 1.2) -> str:
    """SVG path data (even-odd) of the part's solid region in display coordinates."""
    if t is None or t.region is None or not t.region.any():
        return ""
    cnts, _ = cv2.findContours(t.region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    bx, by = t.bbox[0], t.bbox[1]
    k = view.k
    parts = []
    for c in cnts:
        if cv2.contourArea(c) * k * k < 2.0:
            continue
        c = cv2.approxPolyDP(c, tol / k, True).reshape(-1, 2)
        if len(c) < 3:
            continue
        pts = [((x + bx + shift[0] - view.x0) * k, (y + by + shift[1] - view.y0) * k) for x, y in c]
        parts.append("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z")
    return " ".join(parts)


def label_anchor(t: Template, view: View, shift=(0, 0)) -> tuple[float, float]:
    x0, y0, x1, y1 = t.bbox
    return (((x0 + x1) / 2 + shift[0] - view.x0) * view.k, (y0 + shift[1] - view.y0) * view.k)


def evidence_pair(cad: np.ndarray, real: np.ndarray, t: Template, shift, size: int = 150,
                  quality: int = 70) -> tuple[str, str]:
    """Small square crops (CAD | photo) around one part, for the evidence column."""
    x0, y0, x1, y1 = t.bbox
    side = int(max(x1 - x0, y1 - y0) * 1.5)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    v = View(cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side, size)
    return jpeg_uri(cad, v, quality), jpeg_uri(real, v, quality, shift)
