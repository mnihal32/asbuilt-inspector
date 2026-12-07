"""Structure checks for parts seen face-on with a round or hexagonal footprint (bolt heads, nuts).

Contrast features (detection.py) say whether *something* differs from the bare
surface. An empty bolt hole also differs: it has a sharp rim, a dark inside and a
rim highlight. These two checks ask whether that something has the *shape* of a
head of the size the mask predicts. Both are rotation-invariant and use only the
mask's geometry and the photo, never CAD colours.

**Edge-ring position.** From the mask centre, cast ``N_ANGLES`` rays. On each
ray find the radius of the strongest radial edge between ``R_RANGE`` x r_eq,
where r_eq is the equal-area radius of the mask footprint. Fit one circle to
those edge points (least squares, refitted on inliers), because the real head is
often several pixels off the mask centre. ``position`` = fitted radius / r_eq;
``consistency`` = share of rays whose edge lies within ``CONSIST_TOL`` x r_eq of
the circle. If no plausible circle exists (radius outside ``R_RANGE`` or centre
more than 0.5 x r_eq away), the median radius around the mask centre is used.

Where a head's outline should fall follows from hexagon geometry: for a regular
hexagon, the flats sit at 0.952 x r_eq and the corners at 1.100 x r_eq.
``HEAD_BAND`` widens that to 0.85-1.20 for perspective and misregistration.
A standard clearance hole (ISO 273 medium: 9 mm for M8, 11 mm for M10) has a rim
at about 0.66 x the head's r_eq, which is well inside the band.

**Inner texture.** The mean gradient inside a disc of ``CORE_FRAC`` x the fitted
ring radius, centred on the fitted ring, relative to the bare-surface reference
ring. So it measures the inside of whatever ring was found: a stamped head face
is textured, the inside of a hole or a painted-over patch is smooth. Half the
ring radius keeps the disc clear of the ring's own edge after blurring.

Known bias: these checks were proposed after looking at the two empty holes in
TestCase2, so their result on those two holes is not independent validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

N_ANGLES = 72
R_RANGE = (0.30, 1.25)
CONSIST_TOL = 0.10
HEAD_BAND = (0.85, 1.20)
CORE_FRAC = 0.5
# Face-on footprint: a regular hexagon has solidity 1.0, aspect 1.155 and circularity 0.907.
FACE_ON_MIN_SOLIDITY = 0.90
FACE_ON_MAX_ASPECT = 1.30
FACE_ON_MIN_CIRCULARITY = 0.80


@dataclass(frozen=True)
class Footprint:
    solidity: float
    aspect: float
    circularity: float
    r_eq: float
    cx: float            # centroid, in the coordinates of the mask given
    cy: float
    face_on: bool


def footprint(region: np.ndarray) -> Footprint:
    m = region.astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    area = float(m.sum())
    hull = float(cv2.contourArea(cv2.convexHull(c)))
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    perim = float(cv2.arcLength(c, True))
    solidity = area / max(hull, 1.0)
    aspect = max(w, h) / max(min(w, h), 1.0)
    circularity = 4 * np.pi * area / max(perim * perim, 1.0)
    mo = cv2.moments(m, binaryImage=True)
    face_on = solidity >= FACE_ON_MIN_SOLIDITY and aspect <= FACE_ON_MAX_ASPECT and circularity >= FACE_ON_MIN_CIRCULARITY
    return Footprint(solidity, aspect, circularity, float(np.sqrt(area / np.pi)),
                     mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], bool(face_on))


def radial_peaks(gx: np.ndarray, gy: np.ndarray, cx: float, cy: float, r_eq: float,
                 n_angles: int = N_ANGLES, r_range: tuple[float, float] = R_RANGE) -> np.ndarray:
    """Radius (in units of r_eq) of the strongest radial edge on each ray; NaN for rays leaving the image."""
    radii = np.arange(r_range[0] * r_eq, r_range[1] * r_eq, 1.0, dtype=np.float32)
    theta = np.linspace(0, 2 * np.pi, n_angles, endpoint=False, dtype=np.float32)
    cos, sin = np.cos(theta)[:, None], np.sin(theta)[:, None]
    mx = (cx + radii[None, :] * cos).astype(np.float32)
    my = (cy + radii[None, :] * sin).astype(np.float32)
    sx = cv2.remap(gx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    sy = cv2.remap(gy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    radial = np.abs(sx * cos + sy * sin)
    radial = cv2.filter2D(radial, -1, np.array([[0.25, 0.5, 0.25]], np.float32), borderType=cv2.BORDER_REPLICATE)
    peaks = radii[np.argmax(radial, axis=1)] / r_eq
    h, w = gx.shape
    inside = (mx.min(1) >= 0) & (my.min(1) >= 0) & (mx.max(1) <= w - 1) & (my.max(1) <= h - 1)
    return np.where(inside, peaks, np.nan).astype(np.float64)


@dataclass(frozen=True)
class Ring:
    position: float      # fitted ring radius / r_eq
    consistency: float   # share of rays whose edge lies within CONSIST_TOL x r_eq of the fitted circle
    cx: float            # fitted centre (same coordinates as the centre given)
    cy: float
    radius_px: float
    fitted: bool         # False: no plausible circle; mask centre and median radius used instead


def _kasa(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Least-squares circle through points (Kasa fit)."""
    a = np.c_[x, y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(a, -(x * x + y * y), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    return float(cx), float(cy), float(np.sqrt(r2)) if r2 > 0 else float("nan")


def fit_ring(peaks: np.ndarray, cx: float, cy: float, r_eq: float) -> Ring:
    """Fit a circle to the per-ray edge points, so a head a few pixels off the mask centre is still one ring."""
    theta = np.linspace(0, 2 * np.pi, peaks.size, endpoint=False)
    ok = ~np.isnan(peaks)
    if ok.sum() < 0.5 * peaks.size:
        return Ring(float("nan"), float("nan"), cx, cy, float("nan"), False)
    r = np.where(ok, peaks, 0) * r_eq
    px, py = cx + r * np.cos(theta), cy + r * np.sin(theta)
    use = ok.copy()
    fcx, fcy, fr = cx, cy, float("nan")
    for _ in range(3):                       # refit on inliers twice
        fcx, fcy, fr = _kasa(px[use], py[use])
        if not np.isfinite(fr):
            break
        inl = ok & (np.abs(np.hypot(px - fcx, py - fcy) - fr) <= 0.2 * r_eq)
        if inl.sum() < 0.5 * ok.sum():
            break
        use = inl
    plausible = (np.isfinite(fr) and R_RANGE[0] * r_eq <= fr <= R_RANGE[1] * r_eq
                 and np.hypot(fcx - cx, fcy - cy) <= 0.5 * r_eq)
    if plausible:
        res = np.abs(np.hypot(px - fcx, py - fcy) - fr)[ok]
        return Ring(fr / r_eq, float(np.mean(res <= CONSIST_TOL * r_eq)), fcx, fcy, fr, True)
    med = float(np.median(peaks[ok]))
    return Ring(med, float(np.mean(np.abs(peaks[ok] - med) <= CONSIST_TOL)), cx, cy, med * r_eq, False)


def core_mask(shape: tuple[int, int], cx: float, cy: float, radius: float) -> np.ndarray:
    """Disc of CORE_FRAC x ``radius`` around (cx, cy): the inside of the ring that was found."""
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= (CORE_FRAC * radius) ** 2
