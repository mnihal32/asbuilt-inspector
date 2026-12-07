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
    edge_score: float = 0.68      # mean aligned-edge response along the CAD outline
    edge_coverage: float = 0.70   # share of outline with a clear matching edge
    appearance_rel: float = 0.80  # DINOv2 similarity relative to the part's identical siblings
    edge_scale: float = 0.05      # margin that gives ~73% confidence
    appearance_scale: float = 0.08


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
    appearance: float | None = None       # DINOv2 CAD-vs-photo similarity (raw)
    appearance_rel: float | None = None   # raw / median of identical siblings in the same photo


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


def sibling_groups(visible: dict[str, Template]) -> dict[str, list[str]]:
    """For each part, the other visible parts that should look the same: same part type,
    and a similar size and shape in the CAD view (a nut seen edge-on is not a sibling of
    one seen face-on)."""
    def dims(t):
        w, h = t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1]
        return t.area, w / max(h, 1)

    out = {}
    for n, t in visible.items():
        a, r = dims(t)
        out[n] = [m for m, u in visible.items() if m != n and part_type(m) == part_type(n)
                  and 0.6 < dims(u)[0] / a < 1.67 and 0.75 < dims(u)[1] / r < 1.33]
    return out


def _conf(margin: float, scale: float) -> float:
    """Confidence from the distance to the decision threshold: 50% on the line, rising smoothly.

    A logistic curve, so a part just past the threshold reads ~60-75% and only a
    clear margin reads 95%+. `scale` is the margin that gives ~73%.
    """
    return float(np.clip(1.0 / (1.0 + np.exp(-abs(margin) / scale)), 0.5, 0.99))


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
        self.siblings = sibling_groups(self.visible)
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

        def edges_ok(e) -> bool:
            return e.score >= self.th.edge_score and e.coverage >= self.th.edge_coverage

        # Raw CAD-vs-photo similarity depends on the part's shape, size and lighting, so it is
        # only compared between identical parts in the same photo: an odd one out is suspect.
        relative = {}
        for n, sibs in self.siblings.items():
            ref = [appearance[s] for s in sibs if s in appearance and edges_ok(evid[s])]
            if n in appearance and len(ref) >= 2:
                relative[n] = (appearance[n] / max(float(np.median(ref)), 1e-6), len(ref))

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
            rel, n_ref = relative.get(p.name, (None, 0))
            base.update(centroid=(int(t.xs.mean()), int(t.ys.mean())), shift=(e.dx, e.dy),
                        edge_score=round(e.score, 3), edge_coverage=round(e.coverage, 3),
                        appearance=None if a is None else round(a, 3),
                        appearance_rel=None if rel is None else round(rel, 3))
            m_score, m_cov = e.score - self.th.edge_score, e.coverage - self.th.edge_coverage
            edge_conf = _conf(min(m_score, m_cov), self.th.edge_scale)
            if m_score < 0 or m_cov < 0:
                results.append(PartResult(p.name, p.value, MISSING, edge_conf,
                                          f"No matching outline in the photo (edge match {e.score:.2f}, "
                                          f"coverage {e.coverage:.0%}).", **base))
                continue
            app_conf = None if rel is None else _conf(rel - self.th.appearance_rel, self.th.appearance_scale)
            if rel is not None and rel < self.th.appearance_rel:
                results.append(PartResult(p.name, p.value, SUSPECT, app_conf,
                                          f"Outline found, but it looks unlike its {n_ref} identical parts "
                                          f"(appearance {rel:.0%} of theirs). Covered, replaced or damaged? "
                                          f"Needs review.", **base))
                continue
            conf = edge_conf if app_conf is None else min(edge_conf, app_conf)
            results.append(PartResult(p.name, p.value, PRESENT, conf,
                                      f"Outline matches (edge match {e.score:.2f}, coverage {e.coverage:.0%})"
                                      + ("" if rel is None else f"; looks like its identical parts ({rel:.0%})")
                                      + ".", **base))

        return ImageResult(self.case.name, photo.name, photo_label(photo), self.w, self.h,
                           {"scale": round(al.scale, 4), "tx": al.tx, "ty": al.ty},
                           results, round(time.time() - t0, 2), signals)
