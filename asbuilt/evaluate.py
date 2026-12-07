"""Score the inspector against the answer key (eval/answer_key.json)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import MISSING, NOT_VISIBLE, PRESENT, SUSPECT, ImageResult


@dataclass
class Score:
    tp: int = 0   # absent part flagged (missing/suspect)
    fn: int = 0   # absent part reported present
    tn: int = 0   # present part reported present
    fp: int = 0   # present part flagged
    rows: list = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        n = self.tp + self.fn + self.tn + self.fp
        return (self.tp + self.tn) / n if n else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    def add(self, other: "Score") -> None:
        self.tp += other.tp; self.fn += other.fn; self.tn += other.tn; self.fp += other.fp
        self.rows += other.rows


def load_key(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def score_image(res: ImageResult, absent: set[str]) -> Score:
    s = Score()
    for p in res.parts:
        if p.status == NOT_VISIBLE:
            if p.name in absent:
                s.fn += 1
                s.rows.append((res.label, p.name, "absent", p.status, False))
            continue
        flagged = p.status in (MISSING, SUSPECT)
        expected_absent = p.name in absent
        ok = flagged == expected_absent
        if expected_absent:
            s.tp += ok; s.fn += not ok
        else:
            s.tn += ok; s.fp += not ok
        s.rows.append((res.label, p.name, "absent" if expected_absent else "present", p.status, ok))
    return s
