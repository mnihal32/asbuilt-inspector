"""Shape evidence for one part: do real-photo edges follow the part's CAD outline?

Colour is useless here (the CAD render is false-coloured), so every feature is
built from edges. For a part we take its outline from the mask (with the outline
normal direction), then measure how strongly the photo has an edge running the
same way along that outline. A small shift search absorbs a few pixels of
misregistration and also gives the part's position offset (used in Part 2).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

N_BINS = 8  # orientation bins over [0, pi)


@dataclass
class Gradients:
    mag: np.ndarray       # gradient magnitude (float32)
    ang: np.ndarray       # gradient orientation in [0, pi)
    ref: float            # robust "strong edge" level on the object (95th percentile)


@dataclass
class Template:
    ys: np.ndarray        # outline pixel rows (crop coordinates)
    xs: np.ndarray        # outline pixel cols
    bins: np.ndarray      # orientation bin of the outline normal at each pixel
    area: int             # solid visible pixels of the part (render speckle removed)
    raw_area: int         # all mask pixels with this value, speckle included
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 in image coordinates
    region: np.ndarray | None = None  # solid part mask inside bbox (uint8)

    @property
    def visible(self) -> bool:
        return self.ys.size > 0


@dataclass
class EdgeEvidence:
    score: float          # mean normalised edge response along the outline at the best shift (0..1)
    coverage: float       # fraction of outline pixels with a clear matching edge at the best shift
    dx: int               # best shift (pixels) photo vs CAD
    dy: int
    baseline: float       # same score with the outline placed away from the part (chance level)
    contrast: float       # score - baseline


def scale_params(shape: tuple[int, ...]) -> dict:
    """Resolution-relative parameters so 12 MP and 6 MP photos behave the same."""
    diag = float(np.hypot(shape[0], shape[1]))
    return {
        "blur": max(1.0, 0.0004 * diag),
        "radius": max(2, int(round(0.0012 * diag))),   # edge tolerance (dilation radius)
        "search": max(4, int(round(0.004 * diag))),    # max misregistration searched
        "local": max(3, int(round(0.0025 * diag))),    # per-part search around the global offset
        "step": max(1, int(round(0.0005 * diag))),
        "open": max(3, int(round(0.001 * diag)) | 1),           # removes 1-2 px render speckle
        "min_comp": int(0.00002 * shape[0] * shape[1]),        # smallest solid piece kept
        "min_area": int(0.00004 * shape[0] * shape[1]),        # smallest part we will judge
        "diag": diag,
    }


def gradients(img_bgr: np.ndarray, blur: float, object_mask: np.ndarray | None = None) -> Gradients:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), blur)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi).astype(np.float32)
    region = mag[object_mask] if object_mask is not None and object_mask.any() else mag
    ref = float(np.percentile(region, 95)) or 1.0
    return Gradients(mag, ang, ref)


def solid_region(labels: np.ndarray, value: int, params: dict):
    """The part's solid pixels with render speckle removed.

    Hidden parts leak into the CAD mask as scattered 1-2 px lines along other
    parts' edges (z-fighting / anti-aliasing). An opening plus a minimum
    component size keeps only regions that are genuinely visible.
    Returns (mask_crop uint8, (x0, y0, x1, y1), raw_area) or None if absent.
    """
    ys, xs = np.nonzero(labels == value)
    if ys.size == 0:
        return None
    h, w = labels.shape
    pad = int(3 * params["blur"]) + 3
    x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x1, y1 = min(xs.max() + pad + 1, w), min(ys.max() + pad + 1, h)
    m = (labels[y0:y1, x0:x1] == value).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params["open"], params["open"]))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= params["min_comp"]]
    m = np.isin(lab, keep).astype(np.uint8) if keep else np.zeros_like(m)
    if m.any():  # tighten the box to the solid region
        sy, sx = np.nonzero(m)
        nx0, ny0 = max(sx.min() - pad, 0), max(sy.min() - pad, 0)
        nx1, ny1 = min(sx.max() + pad + 1, m.shape[1]), min(sy.max() + pad + 1, m.shape[0])
        m = m[ny0:ny1, nx0:nx1]
        x0, y0, x1, y1 = x0 + nx0, y0 + ny0, x0 + nx1, y0 + ny1
    return m, (int(x0), int(y0), int(x1), int(y1)), int(ys.size)


def part_template(labels: np.ndarray, value: int, params: dict) -> Template | None:
    """Outline pixels of a part's solid region plus the orientation of the outline normal."""
    sr = solid_region(labels, value, params)
    if sr is None:
        return None
    m, (x0, y0, x1, y1), raw_area = sr
    blur = params["blur"]
    if not m.any():
        empty = np.zeros(0, np.int32)
        return Template(empty, empty, empty, 0, raw_area, (x0, y0, x1, y1), m)
    inner = cv2.erode(m, np.ones((3, 3), np.uint8))
    outline = (m - inner).astype(bool)
    # ignore outline pixels that are just the image border
    outline[0, :] = outline[-1, :] = False
    outline[:, 0] = outline[:, -1] = False
    mf = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(blur, 1.5))
    nx = cv2.Sobel(mf, cv2.CV_32F, 1, 0, ksize=3)
    ny = cv2.Sobel(mf, cv2.CV_32F, 0, 1, ksize=3)
    phi = np.mod(np.arctan2(ny, nx), np.pi)
    oy, ox = np.nonzero(outline)
    bins = np.round(phi[oy, ox] / (np.pi / N_BINS)).astype(np.int32) % N_BINS
    return Template(oy + y0, ox + x0, bins, int(m.sum()), raw_area, (x0, y0, x1, y1), m)


def oriented_response(g: Gradients, box: tuple[int, int, int, int], radius: int) -> np.ndarray:
    """Per orientation bin: edge strength aligned with that bin, max-filtered by `radius`."""
    x0, y0, x1, y1 = box
    mag = g.mag[y0:y1, x0:x1]
    ang = g.ang[y0:y1, x0:x1]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    out = np.empty((N_BINS,) + mag.shape, np.float32)
    for b in range(N_BINS):
        w = np.cos(ang - b * np.pi / N_BINS) ** 4
        out[b] = cv2.dilate(mag * w, k)
    return out


def _score_at(resp, t: Template, oy, ox, dx, dy, ref):
    yy, xx = oy + dy, ox + dx
    h, w = resp.shape[1:]
    ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
    if not ok.any():
        return 0.0, 0.0
    v = np.clip(resp[t.bins[ok], yy[ok], xx[ok]] / ref, 0.0, 1.0)
    return float(v.mean()), float((v > 0.35).mean())


def estimate_offset(g: Gradients, templates: list[Template], params: dict) -> tuple[int, int]:
    """Global photo-vs-CAD shift: slide all visible outlines together, keep the best."""
    pts = [t for t in templates if t is not None and t.visible]
    if not pts:
        return 0, 0
    ys = np.concatenate([t.ys for t in pts])
    xs = np.concatenate([t.xs for t in pts])
    bins = np.concatenate([t.bins for t in pts])
    if ys.size > 60000:  # subsample long outlines (the box) for speed
        idx = np.random.default_rng(0).choice(ys.size, 60000, replace=False)
        ys, xs, bins = ys[idx], xs[idx], bins[idx]
    R = max(8, int(round(0.012 * params["diag"])))
    r = params["radius"]
    h, w = g.mag.shape
    box = (max(int(xs.min()) - R - r, 0), max(int(ys.min()) - R - r, 0),
           min(int(xs.max()) + R + r + 1, w), min(int(ys.max()) + R + r + 1, h))
    resp = oriented_response(g, box, r)
    t = Template(ys, xs, bins, 0, 0, box)
    oy, ox = ys - box[1], xs - box[0]

    def search(cx, cy, rad, step):
        best = (-1.0, cx, cy)
        for dy in range(cy - rad, cy + rad + 1, step):
            for dx in range(cx - rad, cx + rad + 1, step):
                sc, _ = _score_at(resp, t, oy, ox, dx, dy, g.ref)
                if sc > best[0]:
                    best = (sc, dx, dy)
        return best

    coarse = max(2, R // 10)
    _, cx, cy = search(0, 0, R, coarse)
    _, cx, cy = search(cx, cy, coarse, 1)
    return int(cx), int(cy)


@dataclass
class Alignment:
    """Photo ≈ CAD mapped by p' = c + s·(p − c) + (tx, ty)."""
    scale: float
    tx: float
    ty: float
    cx: float
    cy: float

    def shift_at(self, x: float, y: float) -> tuple[int, int]:
        return (int(round((self.scale - 1) * (x - self.cx) + self.tx)),
                int(round((self.scale - 1) * (y - self.cy) + self.ty)))


def estimate_alignment(g: Gradients, templates: list[Template], params: dict) -> Alignment:
    """Global translation, then a scale sweep, using every visible outline at once."""
    pts = [t for t in templates if t is not None and t.visible]
    if not pts:
        return Alignment(1.0, 0.0, 0.0, 0.0, 0.0)
    tx, ty = estimate_offset(g, pts, params)
    ys = np.concatenate([t.ys for t in pts]).astype(np.float64)
    xs = np.concatenate([t.xs for t in pts]).astype(np.float64)
    bins = np.concatenate([t.bins for t in pts])
    if ys.size > 30000:
        idx = np.random.default_rng(1).choice(ys.size, 30000, replace=False)
        ys, xs, bins = ys[idx], xs[idx], bins[idx]
    cx, cy = float(xs.mean()), float(ys.mean())
    R = max(8, int(round(0.012 * params["diag"])))
    r = params["radius"]
    h, w = g.mag.shape
    m = R + r + int(0.03 * params["diag"])
    box = (max(int(xs.min()) - m, 0), max(int(ys.min()) - m, 0),
           min(int(xs.max()) + m + 1, w), min(int(ys.max()) + m + 1, h))
    resp = oriented_response(g, box, r)
    best = (-1.0, 1.0, tx, ty)
    fine = max(3, params["local"] // 2)
    for s in np.linspace(0.97, 1.03, 13):
        px = np.round(cx + s * (xs - cx)).astype(np.int64) - box[0]
        py = np.round(cy + s * (ys - cy)).astype(np.int64) - box[1]
        t = Template(py, px, bins, 0, 0, box)
        for dy in range(ty - fine, ty + fine + 1):
            for dx in range(tx - fine, tx + fine + 1):
                sc, _ = _score_at(resp, t, py, px, dx, dy, g.ref)
                if sc > best[0]:
                    best = (sc, float(s), dx, dy)
    return Alignment(best[1], float(best[2]), float(best[3]), cx, cy)


def edge_evidence(g: Gradients, t: Template, params: dict, center: tuple[int, int] = (0, 0),
                  baseline: bool = True) -> EdgeEvidence:
    """Best outline match within a small window around the global offset `center`."""
    r, s, step = params["radius"], params["local"], params["step"]
    cx, cy = center
    h, w = g.mag.shape
    x0, y0, x1, y1 = t.bbox
    bw, bh = x1 - x0, y1 - y0
    # chance level: outline placed one part-size away (capped), 8 directions
    d = int(min(max(bw, bh), 0.08 * params["diag"])) if baseline else 0
    m = s + r + d + max(abs(cx), abs(cy))
    box = (max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, w), min(y1 + m, h))
    resp = oriented_response(g, box, r)
    oy, ox = t.ys - box[1], t.xs - box[0]

    best = (-1.0, 0.0, cx, cy)
    for dy in range(cy - s, cy + s + 1, step):
        for dx in range(cx - s, cx + s + 1, step):
            sc, cov = _score_at(resp, t, oy, ox, dx, dy, g.ref)
            if sc > best[0]:
                best = (sc, cov, dx, dy)

    base = 0.0
    if baseline and d > 0:
        vals = []
        for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            sc, _ = _score_at(resp, t, oy, ox, cx + ux * d, cy + uy * d, g.ref)
            vals.append(sc)
        base = float(np.median(vals))
    return EdgeEvidence(best[0], best[1], best[2], best[3], base, best[0] - base)


def _hog(g: Gradients, region: np.ndarray, box, cells: int = 3, nb: int = 9) -> np.ndarray:
    x0, y0, x1, y1 = box
    mag = g.mag[y0:y1, x0:x1] * region
    ang = g.ang[y0:y1, x0:x1]
    b = np.minimum((ang / np.pi * nb).astype(np.int32), nb - 1)
    h, w = region.shape
    feats = []
    for i in range(cells):
        for j in range(cells):
            sl = (slice(i * h // cells, (i + 1) * h // cells), slice(j * w // cells, (j + 1) * w // cells))
            hist = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=nb)
            feats.append(hist / (np.linalg.norm(hist) + 1e-6))
    return np.concatenate(feats)


def structure_similarity(real_g: Gradients, cad_g: Gradients, t: Template, shift: tuple[int, int],
                         params: dict) -> float:
    """HOG-style cosine similarity of edge-direction patterns inside the part, CAD vs photo."""
    if not t.visible:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * params["radius"] + 1,) * 2)
    region = cv2.dilate(t.region, k).astype(np.float32)
    x0, y0, x1, y1 = t.bbox
    dx, dy = shift
    h, w = real_g.mag.shape
    if x0 + dx < 0 or y0 + dy < 0 or x1 + dx > w or y1 + dy > h:
        return 0.0
    a = _hog(cad_g, region, t.bbox)
    b = _hog(real_g, region, (x0 + dx, y0 + dy, x1 + dx, y1 + dy))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
