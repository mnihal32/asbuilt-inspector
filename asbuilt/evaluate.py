"""Score the inspector against the answer key (eval/answer_key.json)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import MISSING, NOT_VISIBLE, PRESENT, SUSPECT, UNCONFIRMED, ImageResult


@dataclass
class Score:
    tp: int = 0   # absent part flagged (missing/suspect)
    fn: int = 0   # absent part reported present
    tn: int = 0   # present part reported present
    fp: int = 0   # present part flagged
    lk: int = 0   # linked part flagged: shares its outline with an edited part (either answer is accepted)
    rows: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.tn + self.fp + self.lk

    @property
    def correct(self) -> int:
        return self.tp + self.tn + self.lk

    @property
    def accuracy(self) -> float:
        return self.correct / self.n if self.n else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    def add(self, other: "Score") -> None:
        self.tp += other.tp; self.fn += other.fn; self.tn += other.tn; self.fp += other.fp; self.lk += other.lk
        self.rows += other.rows


def load_key(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def linked_parts(insp, absent: set[str]) -> set[str]:
    """Visible parts whose outline runs along an absent/edited part (the washer under a bolt head).

    Editing or removing one part of a fastener stack also changes the photo
    around its neighbour, so a flag on the neighbour is accepted, and counted
    apart. The same rule is used in the stress test.
    """
    return {n for n in insp.visible if n not in absent and any(shares_outline(insp, a, n) for a in absent)}


def score_image(res: ImageResult, absent: set[str], linked: set[str] = frozenset()) -> Score:
    s = Score()
    for p in res.parts:
        if p.status in (NOT_VISIBLE, UNCONFIRMED):   # no claim either way: not scored, unless it was absent
            if p.name in absent:
                s.fn += 1
                s.rows.append((res.label, p.name, "absent", p.status, False))
            continue
        flagged = p.status in (MISSING, SUSPECT)
        if p.name in linked:
            s.lk += flagged; s.tn += not flagged
            s.rows.append((res.label, p.name, "linked", p.status, True))
            continue
        expected_absent = p.name in absent
        ok = flagged == expected_absent
        if expected_absent:
            s.tp += ok; s.fn += not ok
        else:
            s.tn += ok; s.fp += not ok
        s.rows.append((res.label, p.name, "absent" if expected_absent else "present", p.status, ok))
    return s


def stress_test(insp, photo: Path, already_absent: set[str], max_area_frac: float = 0.05) -> list[dict]:
    """Erase each visible component (one at a time) from a real photo and check it gets flagged.

    Large structural parts (box, plates) are skipped: removing them is not a
    realistic assembly defect. Parts already absent in the photo are skipped.
    """
    from .pipeline import MISSING, SUSPECT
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
        flagged = [p.name for p in res.parts if p.status in (MISSING, SUSPECT)]
        others = [n for n in flagged if n != name and n not in already_absent]
        linked = [n for n in others if shares_outline(insp, name, n)]
        rows.append({
            "photo": base.label, "part": name, "status": r[name].status,
            "caught": r[name].status in (MISSING, SUSPECT),
            "unconfirmed": r[name].status == UNCONFIRMED,          # abstained, did not claim present
            "edge_score": r[name].edge_score, "appearance": r[name].appearance,
            "linked_flags": linked,                                # e.g. the washer under an erased bolt head
            "false_alarms": [n for n in others if n not in linked],
        })
    return rows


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
