"""Evidence images: small, traceable crops that show why a part got its result.

Every tile is cut from the full-resolution image around the part's mask region,
so a reviewer can find the same pixels again from the crop box printed on it.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

GREEN, RED, YELLOW, CYAN, MAGENTA, WHITE = (60, 200, 60), (40, 40, 230), (0, 220, 255), (255, 200, 0), (220, 60, 220), (255, 255, 255)


def crop_box(bbox: tuple[int, int, int, int], pad: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """bbox grown by ``pad`` on every side, clipped to the image (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = bbox
    h, w = shape[:2]
    return max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, w), min(y1 + pad, h)


def outline(img: np.ndarray, mask: np.ndarray, color, thickness: int = 2) -> np.ndarray:
    """Draw the outer contours of a boolean mask (same size as img) onto a copy of img."""
    out = img.copy()
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, color, thickness, lineType=cv2.LINE_AA)
    return out


def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        g = img.astype(np.float32)
        g = np.clip(255 * (g - g.min()) / max(float(g.max() - g.min()), 1e-6), 0, 255).astype(np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return img


def caption(img: np.ndarray, lines: list[str], scale: float = 0.45) -> np.ndarray:
    """Add a white text band under the image."""
    lh = int(22 * scale / 0.45)
    band = np.full((lh * len(lines) + 6, img.shape[1], 3), 255, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(band, t, (4, lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([img, band])


def row(tiles: list[np.ndarray], height: int = 200, gap: int = 4) -> np.ndarray:
    """Resize tiles to one height and place them side by side."""
    rs = []
    for t in tiles:
        t = to_bgr(t)
        w = max(1, int(round(t.shape[1] * height / t.shape[0])))
        rs.append(cv2.resize(t, (w, height), interpolation=cv2.INTER_AREA))
        rs.append(np.full((height, gap, 3), 255, np.uint8))
    return np.hstack(rs[:-1])


def stack(rows: list[np.ndarray], gap: int = 6) -> np.ndarray:
    width = max(r.shape[1] for r in rows)
    out = []
    for r in rows:
        out.append(cv2.copyMakeBorder(r, 0, gap, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return np.vstack(out)


def save_jpeg(path: Path | str, img: np.ndarray, quality: int = 85) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return path


def wrap(text: str, width: int = 150) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


def fastener_panel(photo, cad, labels, m, v, decision=None, gt=None) -> np.ndarray:
    """Evidence for one fastener-sized part: where we looked, what was measured, and the outcome.

    Tiles: photo (green = mask part, yellow = search region, magenta = bare-surface reference,
    cyan circle = fitted edge ring, red circle = inner-texture disc, white dots = per-ray edges) |
    gradient | pixels brighter (red) / darker (blue) than the reference | CAD | null spots (cyan boxes).
    """
    x0, y0, x1, y1 = crop_box(v.bbox, max(30, v.size // 2), labels.shape)
    wx0, wy0 = m.window[:2]
    sl = (slice(y0 - wy0, y1 - wy0), slice(x0 - wx0, x1 - wx0))
    region = v.full_mask(labels.shape)[y0:y1, x0:x1]
    roi, ring = m.roi[sl], m.ring[sl]
    ph = photo[y0:y1, x0:x1]
    thick = max(1, v.size // 90)

    t1 = ph.copy()
    t1[ring] = (0.55 * t1[ring] + 0.45 * np.array(MAGENTA)).astype(np.uint8)
    t1 = outline(outline(t1, region, GREEN, thick + 1), roi, YELLOW, thick + 1)
    s = m.structure
    if s.get("face_on") and m.centre is not None and "ring_radius_px" in s:
        cx, cy = m.centre[0] + wx0 - x0, m.centre[1] + wy0 - y0
        rcx, rcy = cx + s["ring_dx"], cy + s["ring_dy"]
        rr = s["ring_radius_px"]
        cv2.circle(t1, (int(round(rcx)), int(round(rcy))), int(round(rr)), CYAN, thick + 1, cv2.LINE_AA)
        cv2.circle(t1, (int(round(rcx)), int(round(rcy))), int(round(0.5 * rr)), RED, thick + 1, cv2.LINE_AA)
        if m.peaks is not None:
            th = np.linspace(0, 2 * np.pi, m.peaks.size, endpoint=False)
            r_eq = s["r_eq"]
            for t, p in zip(th, m.peaks):
                if not np.isnan(p):
                    cv2.circle(t1, (int(cx + p * r_eq * np.cos(t)), int(cy + p * r_eq * np.sin(t))), thick + 1, WHITE, -1)

    g = cv2.GaussianBlur(cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    t2 = outline(cv2.cvtColor(np.clip(grad * 255 / max(np.percentile(grad, 99.5), 1), 0, 255).astype(np.uint8),
                              cv2.COLOR_GRAY2BGR), roi, YELLOW, 1)
    p1, p99 = np.percentile(g[ring], [1, 99]) if ring.any() else (0, 255)
    t3 = (0.35 * ph).astype(np.uint8)
    t3[(g > p99) & roi] = (60, 60, 255)
    t3[(g < p1) & roi] = (255, 140, 40)
    t3 = outline(t3, roi, YELLOW, 1)
    t4 = outline(cad[y0:y1, x0:x1], region, GREEN, thick + 1)
    cx0, cy0, cx1, cy1 = m.window
    ctx = photo[cy0:cy1, cx0:cx1].copy()
    for bx0, by0, bx1, by1 in m.null_boxes:
        cv2.rectangle(ctx, (bx0 - cx0, by0 - cy0), (bx1 - cx0, by1 - cy0), CYAN, max(2, v.size // 40))
    ctx = outline(ctx, m.roi, YELLOW, max(2, v.size // 30))

    head = f"{m.part}  |  crop x{x0}-{x1} y{y0}-{y1}  |  parent {m.parent}, search tolerance {m.tol_px}px, {m.n_null} null spots"
    if gt:
        head += f"  |  answer key: {gt.get('expected_outcome') or 'excluded'} [{gt.get('certainty')}]"
    lines = [head]
    if decision is not None:
        lines += wrap(f"OUTCOME: {decision.outcome} ({decision.rule}) - {decision.reason}", 165)
    else:
        lines.append("  ".join(f"{k} margin {m.margin.get(k, float('nan')):+.1f}" for k in m.margin))
    lines.append("tiles: photo (green mask part, yellow search region, magenta reference, cyan fitted ring, red centre disc, "
                 "white per-ray edges) | gradient | red brighter / blue darker than reference | CAD | null spots")
    return caption(row([t1, t2, t3, t4, ctx], height=200), lines, scale=0.42)
