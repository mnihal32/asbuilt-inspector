"""Part 2 proof-of-concept: is a present part in the right place and the right size?

* Position: search a wide window for the part's CAD outline in the photo and
  compare where it is found with where the global CAD-to-photo alignment says
  it should be. The difference is the displacement.
* Size: scale the CAD outline about its centre and keep the best-matching
  scale. 1.00 means the same size as designed.
* Millimetres: a pixel scale from a part of known standard size. Here: the
  front hex heads (ISO 4032 style hex, M10, 16 mm across flats). In production
  the scale comes from the CAD model's real dimensions and the camera pose.

Limits on this data: the CAD view and the photo differ slightly in perspective,
which a 2-D alignment cannot remove, so untouched parts already show a few px of
residual offset. That residual sets the noise floor for "misplaced".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .features import Alignment, Gradients, Template, _score_at, oriented_response

M10_ACROSS_FLATS_MM = 16.0


@dataclass
class Placement:
    name: str
    expected: tuple[int, int]     # shift the global alignment predicts at this part
    found: tuple[int, int]        # shift where the outline matches best
    offset_px: float              # |found - expected|
    offset_mm: float | None
    scale: float                  # best size ratio photo / CAD
    score: float                  # edge match at the found position


def _scaled(t: Template, s: float) -> tuple[np.ndarray, np.ndarray]:
    cy, cx = t.ys.mean(), t.xs.mean()
    return (np.round(cy + s * (t.ys - cy)).astype(np.int64), np.round(cx + s * (t.xs - cx)).astype(np.int64))


def locate(g: Gradients, t: Template, params: dict, center: tuple[int, int], window: int,
           scales=(1.0,)) -> tuple[float, int, int, float]:
    """Best (score, dx, dy, scale) of the outline within ±window around `center`."""
    r = params["radius"]
    h, w = g.mag.shape
    x0, y0, x1, y1 = t.bbox
    smax = max(scales)
    grow = int(max(x1 - x0, y1 - y0) * (smax - 1) / 2) + 2
    m = window + r + grow + max(abs(center[0]), abs(center[1]))
    box = (max(x0 - m, 0), max(y0 - m, 0), min(x1 + m, w), min(y1 + m, h))
    resp = oriented_response(g, box, r)
    best = (-1.0, center[0], center[1], 1.0)
    for s in scales:
        ys, xs = _scaled(t, s)
        oy, ox = ys - box[1], xs - box[0]
        coarse = max(2, window // 12)
        cand = (-1.0, center[0], center[1])
        for dy in range(center[1] - window, center[1] + window + 1, coarse):
            for dx in range(center[0] - window, center[0] + window + 1, coarse):
                sc, _ = _score_at(resp, t, oy, ox, dx, dy, g.ref)
                if sc > cand[0]:
                    cand = (sc, dx, dy)
        _, cx, cy = cand
        for dy in range(cy - coarse, cy + coarse + 1):
            for dx in range(cx - coarse, cx + coarse + 1):
                sc, _ = _score_at(resp, t, oy, ox, dx, dy, g.ref)
                if sc > best[0]:
                    best = (sc, dx, dy, float(s))
    return best


def hex_across_flats_px(t: Template) -> float:
    """Across-flats size of a fully visible regular hexagon from its area: A = (√3/2)·s²."""
    return math.sqrt(2.0 * t.area / math.sqrt(3.0))


def pixels_per_mm(templates: dict[str, Template], across_flats_mm: float = M10_ACROSS_FLATS_MM) -> float | None:
    """Median px/mm over the visible hex heads (names containing 'hex')."""
    vals = [hex_across_flats_px(t) / across_flats_mm for n, t in templates.items()
            if "hex" in n.lower() and t is not None and t.area > 5000]
    return float(np.median(vals)) if vals else None


def measure_part(g: Gradients, t: Template, name: str, al: Alignment, params: dict,
                 px_per_mm: float | None, window_frac: float = 0.025,
                 scales=(0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15)) -> Placement:
    expected = al.shift_at(float(t.xs.mean()), float(t.ys.mean()))
    window = max(10, int(window_frac * params["diag"]))
    sc, dx, dy, s = locate(g, t, params, expected, window, scales)
    off = float(math.hypot(dx - expected[0], dy - expected[1]))
    return Placement(name, expected, (dx, dy), round(off, 1),
                     None if not px_per_mm else round(off / px_per_mm, 1), round(s, 2), round(sc, 3))


def displacement_demo(insp, photo, target: str, deltas, px_per_mm: float) -> dict:
    """Move one part by known amounts (synthetic) and measure it. Returns rows + noise floor."""
    import cv2

    from .features import estimate_alignment, gradients
    from .synthetic import move_part

    img = insp.case.load_real(photo, (insp.w, insp.h))

    def run(image, names):
        g = gradients(image, insp.params["blur"], insp.object_mask)
        al = estimate_alignment(g, list(insp.visible.values()), insp.params)
        return {n: measure_part(g, insp.visible[n], n, al, insp.params, px_per_mm) for n in names}

    compact = [n for n, t in insp.visible.items()
               if t.area < 0.05 * insp.w * insp.h and (t.bbox[2] - t.bbox[0]) / max(t.bbox[3] - t.bbox[1], 1) > 0.5
               and (t.bbox[3] - t.bbox[1]) / max(t.bbox[2] - t.bbox[0], 1) > 0.5]
    base = run(img, compact)
    noise_px = float(np.median([p.offset_px for p in base.values()]))
    t = insp.visible[target]
    rows = []
    for d in deltas:
        moved = move_part(img, t, base[target].found, d)
        p = run(moved, [target])[target]
        mdx, mdy = p.found[0] - base[target].found[0], p.found[1] - base[target].found[1]
        true_mm = math.hypot(*d) / px_per_mm
        meas_mm = math.hypot(mdx, mdy) / px_per_mm
        err_mm = math.hypot(mdx - d[0], mdy - d[1]) / px_per_mm
        rows.append({"delta_px": list(d), "measured_px": [mdx, mdy], "true_mm": round(true_mm, 1),
                     "meas_mm": round(meas_mm, 1), "err_mm": round(err_mm, 1)})
    # size: enlarge the part 15% in place and read the best scale
    x0, y0, x1, y1 = t.bbox
    dx, dy = base[target].found
    crop = img[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    big = cv2.resize(crop, None, fx=1.15, fy=1.15, interpolation=cv2.INTER_CUBIC)
    out = img.copy()
    hh, ww = big.shape[:2]
    cy, cx = (y0 + y1) // 2 + dy, (x0 + x1) // 2 + dx
    m = cv2.resize((t.region * 255).astype(np.uint8), (ww, hh), interpolation=cv2.INTER_NEAREST)
    m = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.5)[..., None]
    roi = out[cy - hh // 2:cy - hh // 2 + hh, cx - ww // 2:cx - ww // 2 + ww].astype(np.float32)
    out[cy - hh // 2:cy - hh // 2 + hh, cx - ww // 2:cx - ww // 2 + ww] = (m * big + (1 - m) * roi).astype(np.uint8)
    size_meas = run(out, [target])[target].scale
    return {"target": target, "px_per_mm": round(px_per_mm, 2), "noise_px": round(noise_px, 1),
            "noise_mm": round(noise_px / px_per_mm, 1), "moves": rows,
            "size_true": 1.15, "size_measured": size_meas, "size_untouched": base[target].scale,
            "baseline": {n: vars(p) for n, p in base.items()}}
