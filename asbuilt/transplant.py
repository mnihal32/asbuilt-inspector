"""Synthetic edits for Step 4: move a real hole, a real head or a bare patch to another spot.

One code path serves every edit type (hole transplant, head transplant, sham, bare
panel, erase), so differences between types come from the donor, not the pipeline.

Pipeline for one edit:
1. Cut a square donor patch centred (sub-pixel) on the donor's real centre.
2. Rotate it by ``rot_k`` x 90 degrees (exact, no interpolation).
3. Shift it by the target's sub-pixel offset plus a random ``shift`` (bilinear).
4. Match brightness: add the per-channel difference of median brightness on a
   bare annulus (1.35-1.75 x r_eq) between target and donor.
5. Blend with a circular weight of radius ``r_eq x (1 + grow)`` and a linear rim
   ``feather`` px wide, so the edit boundary is never the detector's search region.
6. Matched noise: mixing two noisy images with weights w and 1-w lowers the noise
   variance by 2w(1-w); add noise of exactly that variance back.
7. Re-encode the whole photo as JPEG at ``jpeg_q`` (all edit types alike).

Run 2 passes ``target_surface`` / ``donor_surface`` (step 5b): the blend is confined to the parent
surface at both ends (each mask aligned locally with ``align_surface``), so a plate edge near the part
is neither cut, nor moved, nor copied in from the donor. See ``_surface_guard``.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class EditSpec:
    kind: str                         # H hole transplant | P head transplant | S sham | B bare panel | E erase | J jpeg only
    donor: tuple[float, float]        # (x, y) image coordinates of the donor's real centre
    target: tuple[float, float]       # (x, y) where that centre lands
    r_eq: float                       # equal-area radius of the part footprint, px
    rot_k: int = 0
    grow: float = 0.2                 # blend radius = r_eq x (1 + grow)
    feather: float = 4.0              # width of the linear blend rim, px
    shift: tuple[float, float] = (0.0, 0.0)
    jpeg_q: int | None = None
    noise: bool = True
    seed: int = 0


def blend_weight(size: int, cx: float, cy: float, radius: float, feather: float) -> np.ndarray:
    """1 inside ``radius - feather/2``, 0 outside ``radius + feather/2``, linear in between (0.5 at radius)."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    return np.clip((radius + feather / 2 - d) / max(feather, 1e-6), 0, 1).astype(np.float32)


def residual_sigma(gray: np.ndarray, where: np.ndarray) -> float:
    """Robust spread of fine-scale residual (image minus a sigma-2 blur) on the given pixels."""
    g = gray.astype(np.float32)
    res = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    r = res[where]
    return float(1.4826 * np.median(np.abs(r - np.median(r)))) if r.size else 0.0


def _annulus(size: int, c: float, r0: float, r1: float) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(xx - c, yy - c)
    return (d >= r0) & (d <= r1)


def apply_edit(photo: np.ndarray, spec: EditSpec, target_surface: np.ndarray | None = None,
               donor_surface: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (edited photo, full-size blend weight). With ``target_surface`` (bool, full image) the
    blend is confined to it at the target and to ``donor_surface`` (default: the same mask) at the donor."""
    out = photo.copy()
    weight_full = np.zeros(photo.shape[:2], np.float32)
    if spec.kind == "J":
        return _jpeg(out, spec.jpeg_q), weight_full

    half = int(np.ceil(1.8 * spec.r_eq)) + 4
    size = 2 * half + 1
    tx, ty = spec.target
    tx0, ty0 = int(round(tx)), int(round(ty))
    y0, x0 = ty0 - half, tx0 - half
    if y0 < 0 or x0 < 0 or y0 + size > photo.shape[0] or x0 + size > photo.shape[1]:
        raise ValueError("edit patch leaves the image")

    donor = cv2.getRectSubPix(photo, (size, size), (float(spec.donor[0]), float(spec.donor[1])))
    dx, dy = (tx - tx0) + spec.shift[0], (ty - ty0) + spec.shift[1]
    donor = _prepare(donor, spec.rot_k, dx, dy)
    target = out[y0:y0 + size, x0:x0 + size].astype(np.float32)
    donor = donor.astype(np.float32)

    ann = _annulus(size, half, 1.35 * spec.r_eq, 1.75 * spec.r_eq)
    donor += np.median(target[ann], axis=0) - np.median(donor[ann], axis=0)

    w = blend_weight(size, half, half, spec.r_eq * (1 + spec.grow), spec.feather)
    if target_surface is not None:
        dsurf = target_surface if donor_surface is None else donor_surface
        d_s = cv2.getRectSubPix(dsurf.astype(np.float32), (size, size), (float(spec.donor[0]), float(spec.donor[1])))
        d_s = _prepare(d_s, spec.rot_k, dx, dy) > 0.5
        w *= _surface_guard(target_surface[y0:y0 + size, x0:x0 + size], d_s, spec.feather)
    blended = w[..., None] * donor + (1 - w[..., None]) * target
    if spec.noise:
        sigma = residual_sigma(cv2.cvtColor(target.astype(np.uint8), cv2.COLOR_BGR2GRAY), w == 0)
        rng = np.random.default_rng(spec.seed)
        blended += rng.normal(0, 1, blended.shape).astype(np.float32) * (sigma * np.sqrt(2 * w * (1 - w)))[..., None]
    out[y0:y0 + size, x0:x0 + size] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    weight_full[y0:y0 + size, x0:x0 + size] = w
    return _jpeg(out, spec.jpeg_q), weight_full


def parent_footprint(labels: np.ndarray, value: int, close_px: int = 5) -> np.ndarray:
    """The parent part's outer footprint: its mask, closed by ``close_px`` and with every interior hole
    filled, so the fasteners sitting on it and slivers of hidden parts inside it count as surface."""
    m = cv2.morphologyEx((labels == value).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def align_surface(photo: np.ndarray, surface: np.ndarray, centre: tuple[float, float], half: int,
                  max_shift: int = 20) -> tuple[np.ndarray, tuple[int, int]]:
    """Shift ``surface`` (bool, full image) by the integer offset, within +/-``max_shift`` px, that puts
    its outline inside the patch around ``centre`` on the strongest photo gradient. The CAD-view mask
    is only roughly aligned with the photo (offsets of up to 16 px measured near the TestCase2 M8
    positions), so the mask's plate edge alone does not say where the real plate edge is.
    Returns (shifted surface, (dx, dy)); (0, 0) when the patch holds no outline."""
    h, w = surface.shape
    cx, cy = int(round(centre[0])), int(round(centre[1]))
    pad = half + max_shift
    y0, y1, x0, x1 = max(cy - pad, 0), min(cy + pad + 1, h), max(cx - pad, 0), min(cx + pad + 1, w)
    sub = surface[y0:y1, x0:x1].astype(np.uint8)
    edge = (cv2.morphologyEx(sub, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)
    ys, xs = np.nonzero(edge)
    inner = (np.abs(ys + y0 - cy) <= half) & (np.abs(xs + x0 - cx) <= half)
    ys, xs = ys[inner], xs[inner]
    if ys.size < 20:
        return surface, (0, 0)
    g = cv2.GaussianBlur(cv2.cvtColor(photo[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    scores = {}
    for dy in range(-max_shift, max_shift + 1):
        yy = ys + dy
        for dx in range(-max_shift, max_shift + 1):
            xx = xs + dx
            ok = (yy >= 0) & (yy < sub.shape[0]) & (xx >= 0) & (xx < sub.shape[1])
            scores[(dx, dy)] = float(mag[yy[ok], xx[ok]].mean()) if ok.any() else -1.0
    # Along a straight edge the shift parallel to it is unconstrained: among near-best shifts take the smallest.
    top = max(scores.values())
    best = min((k for k, v in scores.items() if v >= 0.98 * top), key=lambda k: (abs(k[0]) + abs(k[1]), k))
    M = np.float32([[1, 0, best[0]], [0, 1, best[1]]])
    shifted = cv2.warpAffine(surface.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    return shifted, best


def _surface_guard(target_surf: np.ndarray, donor_surf: np.ndarray, feather: float, margin: float = 2.0) -> np.ndarray:
    """0 off the surface and within ``margin`` px of its edge, rising linearly to 1 over ``feather`` px."""
    allowed = (target_surf & donor_surf).astype(np.uint8)
    dist = cv2.distanceTransform(allowed, cv2.DIST_L2, 5)
    return np.clip((dist - margin) / max(feather, 1e-6), 0, 1).astype(np.float32)


def _prepare(patch: np.ndarray, rot_k: int, dx: float, dy: float) -> np.ndarray:
    """Rotate by rot_k x 90 degrees (exact), then shift by (dx, dy) px (bilinear)."""
    patch = np.ascontiguousarray(np.rot90(patch, rot_k))
    if dx or dy:
        patch = cv2.warpAffine(patch, np.float32([[1, 0, dx], [0, 1, dy]]), (patch.shape[1], patch.shape[0]),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return patch


def _jpeg(img: np.ndarray, q: int | None) -> np.ndarray:
    if q is None:
        return img
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
