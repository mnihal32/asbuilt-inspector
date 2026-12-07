"""Appearance check with a vision foundation model (DINOv2, self-supervised ViT).

Edges tell us *whether an outline is there*; they are fooled when a part is
replaced or covered by something that also has edges (a pasted patch, a
scribble). DINOv2 patch features describe *what the region looks like* and are
fairly robust to the CAD render's false colours, so we compare the CAD crop and
the photo crop patch-by-patch inside the part.

Optional: everything works without torch; this signal is then simply skipped.
"""
from __future__ import annotations

import numpy as np
import cv2

from .features import Template

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


class Dino:
    def __init__(self, model_name: str = "facebook/dinov2-small", size: int = 224):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.size = size
        self.grid = size // 14
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(model_name).eval().to(self.device)
        self.name = model_name

    def patch_features(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """(N, grid, grid, D) L2-normalised patch embeddings."""
        if not crops_bgr:
            return np.zeros((0, self.grid, self.grid, 1), np.float32)
        batch = []
        for c in crops_bgr:
            rgb = cv2.cvtColor(cv2.resize(c, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            batch.append(((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1))
        x = self.torch.from_numpy(np.stack(batch)).to(self.device)
        with self.torch.no_grad():
            out = self.model(pixel_values=x).last_hidden_state[:, 1:, :]  # drop CLS
        f = out.reshape(len(crops_bgr), self.grid, self.grid, -1).float().cpu().numpy()
        return f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8)


def square_box(t: Template, shape: tuple[int, int], pad_frac: float = 0.35, shift=(0, 0)):
    x0, y0, x1, y1 = t.bbox
    cx, cy = (x0 + x1) / 2 + shift[0], (y0 + y1) / 2 + shift[1]
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad_frac)
    side = max(side, 32)
    h, w = shape[:2]
    a0, b0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    a1, b1 = int(round(cx + side / 2)), int(round(cy + side / 2))
    return a0, b0, a1, b1


def crop_padded(img: np.ndarray, box) -> np.ndarray:
    """Crop with zero padding where the box leaves the image."""
    a0, b0, a1, b1 = box
    h, w = img.shape[:2]
    out = np.zeros((b1 - b0, a1 - a0) + img.shape[2:], img.dtype)
    sx0, sy0, sx1, sy1 = max(a0, 0), max(b0, 0), min(a1, w), min(b1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - b0:sy1 - b0, sx0 - a0:sx1 - a0] = img[sy0:sy1, sx0:sx1]
    return out


def region_weights(t: Template, box, grid: int) -> np.ndarray:
    """Fraction of each ViT patch covered by the part (grid x grid)."""
    a0, b0, a1, b1 = box
    full = np.zeros((b1 - b0, a1 - a0), np.float32)
    x0, y0, x1, y1 = t.bbox
    reg = t.region.astype(np.float32)
    ox, oy = x0 - a0, y0 - b0
    ys0, xs0 = max(oy, 0), max(ox, 0)
    ys1, xs1 = min(oy + reg.shape[0], full.shape[0]), min(ox + reg.shape[1], full.shape[1])
    full[ys0:ys1, xs0:xs1] = reg[ys0 - oy:ys1 - oy, xs0 - ox:xs1 - ox]
    return cv2.resize(full, (grid, grid), interpolation=cv2.INTER_AREA)


def appearance_scores(dino: Dino, cad: np.ndarray, real: np.ndarray, items: list[tuple[str, Template, tuple[int, int]]],
                      cad_cache: dict | None = None) -> dict[str, float]:
    """Cosine similarity (CAD vs photo) of DINOv2 patches inside each part, weighted by part coverage."""
    if not items:
        return {}
    cad_cache = {} if cad_cache is None else cad_cache
    need = [(n, t) for n, t, _ in items if n not in cad_cache]
    if need:
        feats = dino.patch_features([crop_padded(cad, square_box(t, cad.shape)) for _, t in need])
        for (n, _), f in zip(need, feats):
            cad_cache[n] = f
    real_feats = dino.patch_features([crop_padded(real, square_box(t, real.shape, shift=s)) for _, t, s in items])
    out = {}
    for (n, t, _), rf in zip(items, real_feats):
        w = region_weights(t, square_box(t, cad.shape), dino.grid)
        w = np.where(w > 0.3, w, 0.0)
        if w.sum() == 0:
            w = region_weights(t, square_box(t, cad.shape), dino.grid)
        sim = (cad_cache[n] * rf).sum(-1)
        out[n] = float((sim * w).sum() / (w.sum() + 1e-8))
    return out
