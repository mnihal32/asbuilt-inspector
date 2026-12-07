"""As-built vs as-designed check: for every part in the CAD part list, decide
PRESENT / MISSING / SUSPECT / NOT_VISIBLE in a real photo, with confidence and reason.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import deep
from .dataset import Case, photo_label
from .features import (Alignment, Template, edge_evidence, estimate_alignment, gradients,
                       part_template, scale_params)

PRESENT, MISSING, SUSPECT, NOT_VISIBLE = "present", "missing", "suspect", "not_visible"


@dataclass
class Thresholds:
    edge_score: float = 0.68     # mean aligned-edge response along the CAD outline
    edge_coverage: float = 0.70  # share of outline with a clear matching edge
    appearance: float = 0.40     # DINOv2 CAD-vs-photo patch similarity inside the part


@dataclass
class PartResult:
    name: str
    value: int
    status: str
    confidence: float
    reason: str
    area: int = 0
    raw_area: int = 0
    bbox: tuple[int, int, int, int] | None = None
    centroid: tuple[int, int] | None = None
    shift: tuple[int, int] | None = None
    edge_score: float | None = None
    edge_coverage: float | None = None
    appearance: float | None = None


@dataclass
class ImageResult:
    case: str
    photo: str
    label: str
    width: int
    height: int
    alignment: dict
    parts: list[PartResult]
    seconds: float
    signals: list[str] = field(default_factory=list)

    def by_status(self, status: str) -> list[PartResult]:
        return [p for p in self.parts if p.status == status]

    def counts(self) -> dict[str, int]:
        return {s: len(self.by_status(s)) for s in (PRESENT, MISSING, SUSPECT, NOT_VISIBLE)}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["counts"] = self.counts()
        return d


def part_type(name: str) -> str:
    """'Bolts_M8_3' -> 'Bolts_M8', 'hex nut ... BRep_1.019' -> 'hex nut ... BRep_1'."""
    return re.sub(r"[\s_\-.]*\d+$", "", name.strip()) or name


def _conf(margin: float, scale: float) -> float:
    return float(np.clip(0.5 + abs(margin) / scale, 0.5, 0.99))


class Inspector:
    def __init__(self, case: Case, use_deep: bool = True, thresholds: Thresholds | None = None):
        t0 = time.time()
        self.case = case
        self.th = thresholds or Thresholds()
        self.labels = case.load_mask()
        self.h, self.w = self.labels.shape
        self.params = scale_params(self.labels.shape)
        self.cad = case.load_cad()
        if self.cad.shape[:2] != (self.h, self.w):
            import cv2
            self.cad = cv2.resize(self.cad, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.templates: dict[str, Template | None] = {
            p.name: part_template(self.labels, p.value, self.params) for p in case.parts}
        self.visible = {n: t for n, t in self.templates.items()
                        if t is not None and t.visible and t.area >= self.params["min_area"]}
        self.object_mask = self.labels > 0
        self.dino = None
        self._cad_cache: dict = {}
        if use_deep and deep.available():
            self.dino = deep.Dino()
        self.setup_seconds = time.time() - t0

    def inspect(self, photo: Path | str, image: np.ndarray | None = None) -> ImageResult:
        t0 = time.time()
        photo = Path(photo)
        real = image if image is not None else self.case.load_real(photo, (self.w, self.h))
        g = gradients(real, self.params["blur"], self.object_mask)
        al: Alignment = estimate_alignment(g, list(self.visible.values()), self.params)

        evid = {}
        for name, t in self.visible.items():
            c = al.shift_at(float(t.xs.mean()), float(t.ys.mean()))
            evid[name] = edge_evidence(g, t, self.params, center=c, baseline=False)

        appearance = {}
        signals = ["edge-outline"]
        if self.dino is not None:
            items = [(n, t, (evid[n].dx, evid[n].dy)) for n, t in self.visible.items()]
            appearance = deep.appearance_scores(self.dino, self.cad, real, items, self._cad_cache)
            signals.append("dinov2-appearance")

        results = []
        for p in self.case.parts:
            t = self.templates.get(p.name)
            if t is None:
                results.append(PartResult(p.name, p.value, NOT_VISIBLE, 0.99,
                                          "Not in this camera view (no pixels in the CAD mask)."))
                continue
            base = dict(area=t.area, raw_area=t.raw_area, bbox=t.bbox)
            if p.name not in self.visible:
                why = ("Hidden in this view: the mask only has scattered render speckle for it."
                       if t.area == 0 else f"Too small to judge in this view ({t.area} px).")
                results.append(PartResult(p.name, p.value, NOT_VISIBLE, 0.9, why, **base))
                continue
            e = evid[p.name]
            a = appearance.get(p.name)
            base.update(centroid=(int(t.xs.mean()), int(t.ys.mean())), shift=(e.dx, e.dy),
                        edge_score=round(e.score, 3), edge_coverage=round(e.coverage, 3),
                        appearance=None if a is None else round(a, 3))
            m_score, m_cov = e.score - self.th.edge_score, e.coverage - self.th.edge_coverage
            if m_score < 0 or m_cov < 0:
                conf = _conf(min(m_score, m_cov), 0.25)
                results.append(PartResult(p.name, p.value, MISSING, conf,
                                          f"No matching outline in the photo (edge match {e.score:.2f}, "
                                          f"coverage {e.coverage:.0%}).", **base))
                continue
            edge_conf = _conf(min(m_score, m_cov), 0.25)
            if a is not None and a < self.th.appearance:
                conf = _conf(a - self.th.appearance, 0.2)
                results.append(PartResult(p.name, p.value, SUSPECT, conf,
                                          f"Outline found, but the region does not look like the CAD part "
                                          f"(appearance {a:.2f}). Replaced, covered or damaged? Needs review.", **base))
                continue
            conf = edge_conf if a is None else min(edge_conf, _conf(a - self.th.appearance, 0.2))
            results.append(PartResult(p.name, p.value, PRESENT, conf,
                                      f"Outline matches (edge match {e.score:.2f}, coverage {e.coverage:.0%})"
                                      + ("" if a is None else f"; appearance {a:.2f}") + ".", **base))

        return ImageResult(self.case.name, photo.name, photo_label(photo), self.w, self.h,
                           {"scale": round(al.scale, 4), "tx": al.tx, "ty": al.ty},
                           results, round(time.time() - t0, 2), signals)
