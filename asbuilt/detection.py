"""Detection: photo-only evidence that something part-like sits where the mask puts a part.

The CAD render is never compared with the photo (its colours are false). The mask
only says *where* to look and *how big* the part is; every number below compares
the photo with the photo.

For one inspectable part:

1. **Search region (ROI)**: the part's mask region grown by a tolerance
   ``tol = tol_frac x part size`` to absorb mask-to-photo misregistration
   (measured at about 7 px on TestCase2 bolt heads), minus the mask regions of
   other inspectable parts (so a head and its washer are judged separately).
2. **Parent surface**: the most common neighbouring label among parts at least
   ``parent_area_ratio`` times larger (the box or plate the fastener sits on).
   Parts with no such neighbour (the box and plate themselves) are not measured here.
3. **Reference ring**: the parent-surface pixels nearest to the ROI, as many as
   the ROI has, keeping a tolerance away from every inspectable part.
4. **Features** (ROI statistic relative to the ring, so lighting and paint colour cancel):

   * ``grad_ratio``   mean gradient magnitude, ROI / ring. Edges, stamps, highlights.
   * ``spread_ratio`` intensity inter-quartile range, ROI / ring (+1 grey level each).
   * ``bright_frac``  share of ROI pixels brighter than the ring's 99th percentile.
   * ``dark_frac``    share of ROI pixels darker than the ring's 1st percentile.

5. **Empirical null**: the same ROI shape is placed at up to ``null_samples``
   spots of bare parent surface near the part (within ``null_radius_frac`` part
   sizes), each with its own ring. That shows what every feature looks like when
   *nothing* is there, in this photo, at this scale.
6. **z-score** per feature: (value - null median) / (1.4826 x null MAD), computed
   on log values for the two ratios. ``z_floor`` only guards against a zero MAD.

Nothing here decides present/missing; that is the classification step.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .structure import core_mask, fit_ring, footprint, radial_peaks
from .visibility import PartVisibility

FEATURES = ("grad_ratio", "spread_ratio", "bright_frac", "dark_frac")          # contrast vs bare surface
STRUCT_FEATURES = ("edge_ring_consistency", "core_ratio")                      # face-on parts only (structure.py)
LOG_FEATURES = frozenset({"grad_ratio", "spread_ratio", "core_ratio"})
NULL_QUANTILE = 97.5   # "beyond bare surface" = above this percentile of the part's own null spots


@dataclass(frozen=True)
class Params:
    tol_frac: float = 0.15          # search tolerance, share of part size
    min_tol_px: int = 3
    parent_area_ratio: float = 5.0  # parent surface must be this much larger than the part
    ring_min_px: int = 500
    null_samples: int = 40
    null_radius_frac: float = 3.0   # null spots within this many part sizes of the part
    null_valid_frac: float = 0.98   # share of a null ROI that must lie on bare parent surface
    min_null: int = 8               # fewer valid null spots -> z is not computed
    blur_sigma: float = 1.5
    z_floor: float = 0.01
    seed: int = 0


@dataclass
class Measurement:
    part: str
    value: int
    parent: str | None
    tol_px: int
    roi_px: int
    ring_px: int
    bg_share: float                       # share of the ROI the mask labels background (part on the silhouette)
    features: dict[str, float]
    z: dict[str, float]
    n_null: int
    window: tuple[int, int, int, int]     # x0, y0, x1, y1 of the arrays below, image coordinates
    roi: np.ndarray = field(repr=False)   # bool, window-sized
    ring: np.ndarray = field(repr=False)
    null: dict[str, np.ndarray] = field(repr=False, default_factory=dict)
    null_boxes: list[tuple[int, int, int, int]] = field(repr=False, default_factory=list)  # image coords
    note: str = ""
    # margin = (value - 97.5th percentile of the null) / (1.4826 x null MAD); > 0 means beyond every-day bare surface
    margin: dict[str, float] = field(default_factory=dict)
    structure: dict = field(default_factory=dict)          # footprint shape + edge-ring / inner-texture values
    peaks: np.ndarray | None = field(repr=False, default=None)   # per-ray edge radius / r_eq (face-on parts)
    centre: tuple[float, float] | None = None               # footprint centroid, window coordinates


@dataclass
class LargeMeasurement:
    """Outline check for a large structural part (box, plate): do photo edges follow its mask outline?"""
    part: str
    value: int
    support: float        # share of outline pixels with a photo edge within radius_px
    margin: float         # vs the same outline shifted by 5-15% of the part size (36 shifts)
    n_null: int
    boundary_px: int
    radius_px: int


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _disk(r)) > 0 if r > 0 else mask.copy()


def _iqr(a: np.ndarray) -> float:
    q75, q25 = np.percentile(a, [75, 25])
    return float(q75 - q25)


def _features(gray: np.ndarray, grad: np.ndarray, roi: np.ndarray, ring: np.ndarray) -> dict[str, float]:
    ir, ig = gray[roi], gray[ring]
    p1, p99 = np.percentile(ig, [1, 99])
    return {
        "grad_ratio": float(grad[roi].mean() / max(float(grad[ring].mean()), 1e-3)),
        "spread_ratio": float((_iqr(ir) + 1.0) / (_iqr(ig) + 1.0)),
        "bright_frac": float((ir > p99).mean()),
        "dark_frac": float((ir < p1).mean()),
    }


def _ring(roi: np.ndarray, valid: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` valid pixels nearest to the ROI (all of them if fewer)."""
    cand = valid & ~roi
    if cand.sum() <= n:
        return cand
    dist = cv2.distanceTransform((~roi).astype(np.uint8), cv2.DIST_L2, 5)
    kth = np.partition(dist[cand], n - 1)[n - 1]
    return cand & (dist <= kth)


def _local(box, shape, pad):
    x0, y0, x1, y1 = box
    return max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, shape[1]), min(y1 + pad, shape[0])


def _structure_at(gx, gy, grad, ring, cx, cy, r_eq):
    """Edge-ring position/consistency and inner-texture ratio, rays cast from (cx, cy)."""
    peaks = radial_peaks(gx, gy, cx, cy, r_eq)
    r = fit_ring(peaks, cx, cy, r_eq)
    radius = r.radius_px if np.isfinite(r.radius_px) else r_eq
    core = core_mask(grad.shape, r.cx, r.cy, radius)
    core_ratio = float(grad[core].mean() / max(float(grad[ring].mean()), 1e-3)) if core.any() and ring.any() else float("nan")
    return {"edge_ring_pos": r.position, "edge_ring_consistency": r.consistency, "core_ratio": core_ratio,
            "ring_fitted": r.fitted, "ring_dx": r.cx - cx, "ring_dy": r.cy - cy, "ring_radius_px": radius}, peaks


def _measure_at(gray, grad, gx, gy, valid, roi_crop, ox, oy, n_ring, pad, struct=None):
    """Features for an ROI shape placed with its top-left at (ox, oy) in window coordinates.

    ``struct`` = (cx, cy, r_eq) with the centre relative to the ROI crop's top-left, for face-on parts.
    """
    h, w = roi_crop.shape
    sx0, sy0, sx1, sy1 = _local((ox, oy, ox + w, oy + h), valid.shape, pad)
    roi = np.zeros((sy1 - sy0, sx1 - sx0), bool)
    roi[oy - sy0:oy - sy0 + h, ox - sx0:ox - sx0 + w] = roi_crop
    ring = _ring(roi, valid[sy0:sy1, sx0:sx1], n_ring)
    loc = (slice(sy0, sy1), slice(sx0, sx1))
    feats = _features(gray[loc], grad[loc], roi, ring)
    if struct is not None:
        cx, cy, r_eq = struct
        feats.update(_structure_at(gx[loc], gy[loc], grad[loc], ring, ox - sx0 + cx, oy - sy0 + cy, r_eq)[0])
    return feats, int(ring.sum())


def _transform(x, log: bool):
    return np.log(np.maximum(x, 1e-6)) if log else np.asarray(x, dtype=float)


def _zscore(x: float, null: np.ndarray, log: bool, floor: float) -> float:
    null = null[~np.isnan(null)]
    if np.isnan(x) or null.size == 0:
        return float("nan")
    xt, nt = float(_transform(x, log)), _transform(null, log)
    med = float(np.median(nt))
    mad = 1.4826 * float(np.median(np.abs(nt - med)))
    return float((xt - med) / max(mad, floor))


def _margin(x: float, null: np.ndarray, log: bool, floor: float) -> float:
    """How far beyond the null's 97.5th percentile, in robust null spreads (> 0 = beyond bare surface)."""
    null = null[~np.isnan(null)]
    if np.isnan(x) or null.size == 0:
        return float("nan")
    xt, nt = float(_transform(x, log)), _transform(null, log)
    mad = 1.4826 * float(np.median(np.abs(nt - np.median(nt))))
    return float((xt - np.percentile(nt, NULL_QUANTILE)) / max(mad, floor))


def measure_parts(photo_bgr: np.ndarray, labels: np.ndarray, vis: list[PartVisibility],
                  params: Params = Params(), names: list[str] | None = None) -> list[Measurement]:
    gray_full = cv2.GaussianBlur(cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), params.blur_sigma)
    gx_full = cv2.Sobel(gray_full, cv2.CV_32F, 1, 0, ksize=3)
    gy_full = cv2.Sobel(gray_full, cv2.CV_32F, 0, 1, ksize=3)
    grad_full = cv2.magnitude(gx_full, gy_full)
    shape = labels.shape
    insp = [v for v in vis if v.inspectable]
    name_of = {v.value: v.name for v in vis}
    out: list[Measurement] = []

    for v in insp:
        if names is not None and v.name not in names:
            continue
        bigger = {u.value for u in vis if u.value != v.value and u.largest_solid_px >= params.parent_area_ratio * v.largest_solid_px}
        if not bigger:
            continue  # a large structural part (box, plate): not judged by these features
        tol = max(params.min_tol_px, int(round(params.tol_frac * v.size)))
        radius = int(params.null_radius_frac * v.size)
        wx0, wy0, wx1, wy1 = _local(v.bbox, shape, radius + v.size + 3 * tol)
        L = labels[wy0:wy1, wx0:wx1]
        win = (slice(wy0, wy1), slice(wx0, wx1))
        gray, grad, gx, gy = gray_full[win], grad_full[win], gx_full[win], gy_full[win]

        def paste(u: PartVisibility) -> np.ndarray:
            m = np.zeros(L.shape, bool)
            x0, y0, x1, y1 = u.bbox
            ix0, iy0, ix1, iy1 = max(x0, wx0), max(y0, wy0), min(x1, wx1), min(y1, wy1)
            if ix0 < ix1 and iy0 < iy1:
                m[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = u.region[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
            return m

        region = paste(v)
        band = _dilate(region, tol + max(2, v.size // 4)) & ~region
        vals, counts = np.unique(L[band], return_counts=True)
        keep = [(c, val) for val, c in zip(vals.tolist(), counts.tolist()) if val in bigger]
        if not keep:
            continue
        parent = max(keep)[1]

        # Every other inspectable part except the parent surface itself (which is inspectable too).
        others = np.zeros(L.shape, bool)
        for u in insp:
            if u.value not in (v.value, parent):
                others |= paste(u)

        valid = (L == parent) & ~_dilate(region | others, tol)
        roi = _dilate(region, tol) & ~others
        roi_px = int(roi.sum())
        n_ring = max(roi_px, params.ring_min_px)
        ring = _ring(roi, valid, n_ring)
        feats = _features(gray, grad, roi, ring)

        fp = footprint(region)
        structure = {"face_on": fp.face_on, "solidity": round(fp.solidity, 3), "aspect": round(fp.aspect, 3),
                     "circularity": round(fp.circularity, 3), "r_eq": round(fp.r_eq, 1)}
        peaks = None
        if fp.face_on:
            s, peaks = _structure_at(gx, gy, grad, ring, fp.cx, fp.cy, fp.r_eq)
            feats.update(s)
            structure.update(s)

        # Empirical null: the same ROI shape on bare parent surface nearby.
        ys, xs = np.nonzero(roi)
        rx0, ry0, rx1, ry1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        roi_crop = roi[ry0:ry1, rx0:rx1]
        struct = (fp.cx - rx0, fp.cy - ry0, fp.r_eq) if fp.face_on else None
        step = max(4, v.size // 4)
        cands = []
        for dy in range(-radius, radius + 1, step):
            for dx in range(-radius, radius + 1, step):
                if max(abs(dx), abs(dy)) < v.size:
                    continue
                ox, oy = rx0 + dx, ry0 + dy
                if ox < 0 or oy < 0 or ox + roi_crop.shape[1] > L.shape[1] or oy + roi_crop.shape[0] > L.shape[0]:
                    continue
                if valid[oy:oy + roi_crop.shape[0], ox:ox + roi_crop.shape[1]][roi_crop].mean() >= params.null_valid_frac:
                    cands.append((ox, oy))
        rng = np.random.default_rng(params.seed + v.value)
        if len(cands) > params.null_samples:
            cands = [cands[i] for i in sorted(rng.choice(len(cands), params.null_samples, replace=False))]
        null_rows = [_measure_at(gray, grad, gx, gy, valid, roi_crop, ox, oy, n_ring, v.size, struct)[0] for ox, oy in cands]
        keys = FEATURES + (STRUCT_FEATURES + ("edge_ring_pos",) if fp.face_on else ())
        null = {k: np.array([r[k] for r in null_rows], dtype=float) for k in keys}

        scored = FEATURES + (STRUCT_FEATURES if fp.face_on else ())
        if len(null_rows) >= params.min_null:
            z = {k: _zscore(feats[k], null[k], k in LOG_FEATURES, params.z_floor) for k in scored}
            margin = {k: _margin(feats[k], null[k], k in LOG_FEATURES, params.z_floor) for k in scored}
            note = ""
        else:
            z = {k: float("nan") for k in scored}
            margin = {k: float("nan") for k in scored}
            note = f"only {len(null_rows)} bare-surface spots for the null; z not computed"

        out.append(Measurement(
            part=v.name, value=v.value, parent=name_of[parent], tol_px=tol, roi_px=roi_px,
            ring_px=int(ring.sum()), bg_share=float((L[roi] == 0).mean()), features=feats, z=z,
            n_null=len(null_rows), window=(wx0, wy0, wx1, wy1), roi=roi, ring=ring, null=null,
            null_boxes=[(wx0 + ox, wy0 + oy, wx0 + ox + roi_crop.shape[1], wy0 + oy + roi_crop.shape[0]) for ox, oy in cands],
            note=note, margin=margin, structure=structure, peaks=peaks, centre=(fp.cx, fp.cy)))
    return out


def measure_large_parts(photo_bgr: np.ndarray, labels: np.ndarray, vis: list[PartVisibility],
                        params: Params = Params(), max_points: int = 20000) -> list[LargeMeasurement]:
    """For parts with no larger neighbour (the box, the plate): edge support along the mask outline.

    Null: the same outline shifted by 5, 10 and 15% of the part size in 12 directions.
    Auto-Canny thresholds (0.66 / 1.33 x median grey level) are the usual default, not tuned here.
    """
    gray = cv2.GaussianBlur(cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY), (0, 0), params.blur_sigma)
    med = float(np.median(gray))
    edges = cv2.Canny(gray, 0.66 * med, 1.33 * med)
    dt = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    h, w = labels.shape
    out: list[LargeMeasurement] = []
    for v in vis:
        if not v.inspectable:
            continue
        if any(u.value != v.value and u.largest_solid_px >= params.parent_area_ratio * v.largest_solid_px for u in vis):
            continue                                   # a fastener-sized part: handled by measure_parts
        full = v.full_mask(labels.shape).astype(np.uint8)
        bnd = (full > 0) & (cv2.erode(full, np.ones((3, 3), np.uint8)) == 0)
        bnd[:3, :] = bnd[-3:, :] = False
        bnd[:, :3] = bnd[:, -3:] = False
        ys, xs = np.nonzero(bnd)
        if ys.size > max_points:
            keep = np.random.default_rng(params.seed + v.value).choice(ys.size, max_points, replace=False)
            ys, xs = ys[keep], xs[keep]
        r = max(3, int(round(0.01 * v.size)))

        def support(dx: int, dy: int) -> float:
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            return float(np.mean(dt[yy[ok], xx[ok]] <= r)) if ok.mean() >= 0.8 else float("nan")

        actual = support(0, 0)
        null = np.array([support(int(round(f * v.size * np.cos(t))), int(round(f * v.size * np.sin(t))))
                         for f in (0.05, 0.10, 0.15) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)])
        n_null = int((~np.isnan(null)).sum())
        margin = _margin(actual, null, False, params.z_floor) if n_null >= params.min_null else float("nan")
        out.append(LargeMeasurement(v.name, v.value, actual, margin, n_null, int(ys.size), r))
    return out
