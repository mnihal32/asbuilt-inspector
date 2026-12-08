"""Synthetic stress test: erase each visible component from a real photo and check the outcome.

Scoring against the answer key lives in evaluation.py (tiers from ground_truth/gt.json)."""
from __future__ import annotations

from pathlib import Path

from . import combine as C


def stress_test(insp, photo: Path, already_absent: set[str], max_area_frac: float = 0.05) -> list[dict]:
    """Erase each visible component (one at a time) from a real photo and check it gets flagged.

    Large structural parts (box, plates) are skipped: removing them is not a
    realistic assembly defect. Parts already absent in the photo are skipped.
    """
    from .synthetic import erase_part

    img = insp.case.load_real(photo, (insp.w, insp.h))
    base = insp.inspect(photo, img)
    shifts = {p.name: p.shift for p in base.parts if p.shift}
    rows = []
    for name, t in insp.visible.items():
        if name in already_absent or t.area > max_area_frac * insp.w * insp.h:
            continue
        edited = erase_part(img, t, shifts.get(name, (0, 0)))
        res = insp.inspect(photo, edited)
        r = {p.name: p for p in res.parts}
        others = newly_flagged({p.name: p.outcome for p in base.parts}, {p.name: p.outcome for p in res.parts},
                               skip={name} | set(already_absent))
        linked = [n for n in others if shares_outline(insp, name, n)]
        rows.append({
            "photo": base.label, "part": name, "outcome": r[name].outcome, "status": r[name].status,
            "certainty": r[name].certainty, "edge_score": r[name].edge_score,
            "linked_flags": linked,                                # e.g. the washer under an erased bolt head
            "false_alarms": [n for n in others if n not in linked],
        })
    return rows


_SEVERITY = {C.PRESENT: 0, C.NEEDS_REVIEW: 1, C.MISSING: 2}


def newly_flagged(before: dict[str, str], after: dict[str, str], skip: set[str]) -> list[str]:
    """Parts whose outcome got worse (Present -> Needs Review -> Missing) between two inspections.
    Not Inspectable on either side is not a judgement, so it never counts."""
    return [n for n, o in after.items() if n not in skip and n in before
            and before[n] in _SEVERITY and o in _SEVERITY and _SEVERITY[o] > _SEVERITY[before[n]]]


def shares_outline(insp, a: str, b: str, frac: float = 0.25) -> bool:
    """True if at least `frac` of part b's outline runs along part a (a fastener stack)."""
    import cv2
    import numpy as np

    ta, tb = insp.visible.get(a), insp.visible.get(b)
    if ta is None or tb is None:
        return False
    d = insp.params["radius"] + 8
    x0, y0, _, _ = ta.bbox
    near = cv2.dilate(ta.region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1,) * 2))
    near = np.pad(near, d)
    yy, xx = tb.ys - y0 + d, tb.xs - x0 + d
    ok = (yy >= 0) & (yy < near.shape[0]) & (xx >= 0) & (xx < near.shape[1])
    if not ok.any():
        return False
    return float(near[yy[ok], xx[ok]].astype(bool).sum()) / tb.ys.size >= frac
