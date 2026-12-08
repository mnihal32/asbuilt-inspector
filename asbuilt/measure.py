"""Part 2 proof-of-concept: is a present part in the right place and the right size?

* Position: search a wide window for the part's CAD outline in the photo and
  compare where it is found with where the global CAD-to-photo alignment says
  it should be. The difference is the displacement.
* Size: scale the CAD outline about its centre and keep the best-matching
  scale. 1.00 means the same size as designed.
* Units: pixels first, then % of the part's own size (equal-area diameter), which
  needs no assumption. Millimetres are an extra: a pixel scale from a part of assumed
  standard size (the front hex heads taken as M10, 16 mm across flats) and no
  perspective. In production the scale comes from the CAD model's real dimensions
  and the camera pose.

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
    size_px: float = 0.0          # part size: diameter of a disc with the part's area
    offset_pct: float = 0.0       # offset_px as % of size_px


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
    size = part_size_px(t)
    return Placement(name, expected, (dx, dy), round(off, 1),
                     None if not px_per_mm else round(off / px_per_mm, 1), round(s, 2), round(sc, 3),
                     round(size, 1), round(100 * off / size, 1))


def part_size_px(t: Template) -> float:
    """Diameter of a disc with the part's visible area: a size that needs no shape assumption."""
    return 2.0 * math.sqrt(t.area / math.pi)


def describe_delta(d) -> str:
    dx, dy = int(d[0]), int(d[1])
    parts = ([f"{abs(dx)} px {'right' if dx > 0 else 'left'}"] if dx else []) + \
            ([f"{abs(dy)} px {'down' if dy > 0 else 'up'}"] if dy else [])
    return ", ".join(parts) or "not moved"


def compact_parts(insp) -> list[str]:
    """Visible parts that are small and roughly as wide as tall (fasteners, not the box or edge-on nuts)."""
    out = []
    for n, t in insp.visible.items():
        w, h = t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1]
        if t.area < 0.05 * insp.w * insp.h and 0.5 < w / max(h, 1) < 2.0:
            out.append(n)
    return out


def pick_demo_part(insp, among: set[str] | None = None) -> str | None:
    """The part to move in the demo, chosen without naming it: a compact, solid part (fills at least
    60% of its box, so not a washer ring) nearest the centre of the object; ties go to the smaller.
    ``among``: only these parts (the report passes the parts called Present, so a missing one is never moved)."""
    ys, xs = np.nonzero(insp.object_mask)
    cy, cx = float(ys.mean()), float(xs.mean())
    cands = []
    for n in compact_parts(insp):
        if among is not None and n not in among:
            continue
        t = insp.visible[n]
        w, h = t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1]
        if t.area / max(w * h, 1) >= 0.6:
            d = math.hypot(float(t.xs.mean()) - cx, float(t.ys.mean()) - cy)
            cands.append((round(d / (0.02 * insp.params["diag"])), t.area, n))
    return min(cands)[2] if cands else None


def displacement_demo(insp, photo, target: str, deltas, px_per_mm: float | None) -> dict:
    """Move one part by known amounts (synthetic cut-and-paste in the same photo) and measure it.

    Reports px, then % of the part's size, then mm only when a pixel scale is given. The noise floor
    is the offset of untouched compact parts from where the alignment expects them (median and max).
    This checks self-consistency of the measurement, not accuracy against a real displaced part."""
    import cv2

    from .features import estimate_alignment, gradients
    from .synthetic import move_part

    img = insp.case.load_real(photo, (insp.w, insp.h))

    def run(image, names):
        g = gradients(image, insp.params["blur"], insp.object_mask)
        al = estimate_alignment(g, list(insp.visible.values()), insp.params)
        return {n: measure_part(g, insp.visible[n], n, al, insp.params, px_per_mm) for n in names}

    def mm(px):
        return None if not px_per_mm else round(px / px_per_mm, 1)

    base = run(img, sorted(set(compact_parts(insp)) | {target}))
    untouched = [p for n, p in base.items() if n != target] or list(base.values())
    off_px = [p.offset_px for p in untouched]
    off_pct = [p.offset_pct for p in untouched]
    t = insp.visible[target]
    size = base[target].size_px
    rows = []
    for d in deltas:
        moved = move_part(img, t, base[target].found, d)
        p = run(moved, [target])[target]
        mdx, mdy = p.found[0] - base[target].found[0], p.found[1] - base[target].found[1]
        err = math.hypot(mdx - d[0], mdy - d[1])
        rows.append({"delta_px": list(d), "measured_px": [mdx, mdy], "label": describe_delta(d),
                     "true_px": round(math.hypot(*d), 1), "meas_px": round(math.hypot(mdx, mdy), 1),
                     "err_px": round(err, 1), "err_pct": round(100 * err / size, 1),
                     "true_mm": mm(math.hypot(*d)), "meas_mm": mm(math.hypot(mdx, mdy)), "err_mm": mm(err)})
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
    return {"target": target, "target_size_px": round(size, 1),
            "px_per_mm": None if not px_per_mm else round(px_per_mm, 2),
            "n_noise_parts": len(untouched),
            "noise_px_median": round(float(np.median(off_px)), 1), "noise_px_max": round(float(np.max(off_px)), 1),
            "noise_pct_median": round(float(np.median(off_pct)), 1), "noise_pct_max": round(float(np.max(off_pct)), 1),
            "noise_mm_median": mm(float(np.median(off_px))), "noise_mm_max": mm(float(np.max(off_px))),
            "moves": rows, "size_true": 1.15, "size_measured": size_meas, "size_untouched": base[target].scale,
            "baseline": {n: vars(p) for n, p in base.items()}}
