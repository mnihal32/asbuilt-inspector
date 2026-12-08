"""As-built vs as-designed check: for every part in the CAD part list, decide
PRESENT / MISSING / SUSPECT / UNCONFIRMED / NOT_VISIBLE in a real photo, with a reason; then a
certainty word from measured score noise (certainty.py) and one of four final outcomes (combine.py).
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from . import deep
from .certainty import Sigma, distance, load_sigma, word
from .combine import OUTCOMES, outcome_of, reconcile, second_opinion
from .dataset import Case, photo_label
from .features import (Alignment, EdgeEvidence, Gradients, Template, edge_evidence, estimate_alignment,
                       gradients, part_template, scale_params)
from .synthetic import erase_part

PRESENT, MISSING, SUSPECT, NOT_VISIBLE = "present", "missing", "suspect", "not_visible"
UNCONFIRMED = "unconfirmed"   # in view, but the photo cannot prove it is there (see decide)
STATUSES = (PRESENT, MISSING, SUSPECT, UNCONFIRMED, NOT_VISIBLE)


@dataclass
class Thresholds:
    edge_score: float = 0.68      # mean aligned-edge response along the CAD outline
    edge_coverage: float = 0.70   # share of outline with a clear matching edge
    appearance_rel: float = 0.80  # DINOv2 similarity relative to the part's identical siblings (--deep only)
    # Erase-and-recheck: the outline still matching this well with the part erased means the
    # edges are not the part's. On the assignment photos real parts keep at most 0.68 / 0.77
    # after erasing; thin edge-on parts along the box silhouette keep at least 0.81 / 0.87.
    erased_score: float = 0.75
    erased_coverage: float = 0.82
    erase_max_area: float = 0.05  # parts above this share of the image (box, plates) are not erased


@dataclass
class PartResult:
    name: str
    value: int
    status: str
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
    erased_score: float | None = None     # edge match left after erasing the part from the photo
    erased_coverage: float | None = None
    distance_sigma: float | None = None   # sigmas the deciding scores must move to flip the status (certainty.py)
    certainty: str | None = None          # clear / borderline / review (None when not in view)
    outcome: str | None = None            # Present / Missing / Needs Review / Not Inspectable (combine.py)
    outcome_rule: str | None = None       # why: certainty band, disagreement, or the edge pipeline's call
    second_outcome: str | None = None     # classical inspector's outcome (None: not run for this part)
    second_reason: str | None = None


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
        return {s: len(self.by_status(s)) for s in STATUSES}

    def outcome_counts(self) -> dict[str, int]:
        return {o: sum(p.outcome == o for p in self.parts) for o in OUTCOMES}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["counts"] = self.counts()
        d["outcome_counts"] = self.outcome_counts()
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


def decide(e: EdgeEvidence, erased: EdgeEvidence | None, rel: float | None, n_ref: int,
           th: Thresholds) -> tuple[str, str]:
    """Status and reason for one part in view (how sure: certainty.distance, from measured noise).

    e:       does the photo have edges along the part's CAD outline?
    erased:  the same search after erasing the part from the photo (None: not checked). If the
             outline still matches, the edges belong to something else, typically the box
             silhouette a thin, edge-on part lies along, so they cannot prove the part is there.
    rel:     appearance relative to the part's identical siblings (None: too few siblings, or --deep off).
    """
    if e.score < th.edge_score or e.coverage < th.edge_coverage:
        return MISSING, f"No matching outline in the photo (edge match {e.score:.2f}, coverage {e.coverage:.0%})."
    if rel is not None and rel < th.appearance_rel:
        return SUSPECT, (f"Outline found, but it looks unlike its {n_ref} identical parts "
                         f"(appearance {rel:.0%} of theirs). Covered, replaced or damaged? Needs review.")
    unspecific = (erased is not None and erased.score >= th.erased_score
                  and erased.coverage >= th.erased_coverage)
    if unspecific and rel is None:
        return UNCONFIRMED, (f"Outline still matches with the part erased (edge match {erased.score:.2f}): "
                             f"the edges belong to what it lies along, so this view can't confirm it.")
    if unspecific:
        return PRESENT, (f"Looks like its identical parts ({rel:.0%}); its outline alone can't "
                         f"prove it (it still matches with the part erased).")
    return PRESENT, (f"Outline matches (edge match {e.score:.2f}, coverage {e.coverage:.0%})"
                     + ("" if rel is None else f"; looks like its identical parts ({rel:.0%})") + ".")


class Inspector:
    def __init__(self, case: Case, use_deep: bool = False, thresholds: Thresholds | None = None,
                 sigma: Sigma | None = None, use_second: bool = True):
        t0 = time.time()
        self.case = case
        self.th = thresholds or Thresholds()
        self.sigma = sigma or load_sigma()
        self.use_second = use_second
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

        evid, centers = {}, {}
        for name, t in self.visible.items():
            centers[name] = al.shift_at(float(t.xs.mean()), float(t.ys.mean()))
            evid[name] = edge_evidence(g, t, self.params, center=centers[name], baseline=False)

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

        # Erase-and-recheck every part whose outline was found (large structural parts excepted).
        max_area = self.th.erase_max_area * self.w * self.h
        erased = {n: self.erased_evidence(real, g.ref, t, evid[n], centers[n])
                  for n, t in self.visible.items() if edges_ok(evid[n]) and t.area <= max_area}

        results = []
        for p in self.case.parts:
            t = self.templates.get(p.name)
            if t is None:
                results.append(PartResult(p.name, p.value, NOT_VISIBLE,
                                          "Not in this camera view (no pixels in the CAD mask)."))
                continue
            base = dict(area=t.area, raw_area=t.raw_area, bbox=t.bbox)
            if p.name not in self.visible:
                why = ("Hidden in this view: the mask only has scattered render speckle for it."
                       if t.area == 0 else f"Too small to judge in this view ({t.area} px).")
                results.append(PartResult(p.name, p.value, NOT_VISIBLE, why, **base))
                continue
            e = evid[p.name]
            er = erased.get(p.name)
            a = appearance.get(p.name)
            rel, n_ref = relative.get(p.name, (None, 0))
            base.update(centroid=(int(t.xs.mean()), int(t.ys.mean())), shift=(e.dx, e.dy),
                        edge_score=round(e.score, 3), edge_coverage=round(e.coverage, 3),
                        appearance=None if a is None else round(a, 3),
                        appearance_rel=None if rel is None else round(rel, 3),
                        erased_score=None if er is None else round(er.score, 3),
                        erased_coverage=None if er is None else round(er.coverage, 3))
            status, reason = decide(e, er, rel, n_ref, self.th)
            d = distance(status, e.score, e.coverage, None if er is None else er.score,
                         None if er is None else er.coverage, self.th, self.sigma)
            base.update(distance_sigma=round(d, 2), certainty=word(d))
            results.append(PartResult(p.name, p.value, status, reason, **base))

        second = {}
        if self.use_second:
            second = second_opinion(real, self.labels, self.case.parts)
            signals.append("classical-second-opinion")
        for r in results:
            appearance_only = (r.status == PRESENT and r.erased_score is not None
                               and r.erased_score >= self.th.erased_score
                               and r.erased_coverage >= self.th.erased_coverage)
            primary, why = outcome_of(r.status, r.certainty, appearance_only)
            d = second.get(r.name)
            r.second_outcome, r.second_reason = (None, None) if d is None else (d.outcome, d.reason)
            r.outcome, rule = reconcile(primary, r.second_outcome)
            r.outcome_rule = why if r.outcome == primary else rule
            if r.outcome == primary and r.second_outcome is not None:
                r.outcome_rule += f"; classical check {r.second_outcome}"

        return ImageResult(self.case.name, photo.name, photo_label(photo), self.w, self.h,
                           {"scale": round(al.scale, 4), "tx": al.tx, "ty": al.ty},
                           results, round(time.time() - t0, 2), signals)

    def erased_evidence(self, real: np.ndarray, ref: float, t: Template, e: EdgeEvidence,
                        center: tuple[int, int]) -> EdgeEvidence:
        """Erase the part where its outline was found, then search for the outline again in a
        window twice as wide. Only a crop around the part is processed, so it is fast."""
        params = dict(self.params, local=2 * self.params["local"])
        x0, y0, x1, y1 = t.bbox
        m = (params["local"] + params["radius"] + max(abs(center[0]), abs(center[1]))
             + int(np.ceil(4 * params["blur"])) + 4)            # search reach + blur support
        cx0, cy0 = max(x0 - m, 0), max(y0 - m, 0)
        cx1, cy1 = min(x1 + m, self.w), min(y1 + m, self.h)
        crop = erase_part(real, t, (e.dx, e.dy))[cy0:cy1, cx0:cx1]
        g = gradients(crop, params["blur"])
        local = replace(t, ys=t.ys - cy0, xs=t.xs - cx0, bbox=(x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0))
        return edge_evidence(Gradients(g.mag, g.ang, ref), local, params, center=center, baseline=False)
