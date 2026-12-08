"""Certainty words from measured score noise (decision D3a).

Each score the edge pipeline compares with a threshold wobbles a little when nothing about the part
changes: the alignment moves (docs/ALIGNMENT_WOBBLE.md), the photo is re-encoded or blurred.
``scripts/measure_noise.py`` measures that wobble (sigma) per score and writes it to
``asbuilt/noise_sigma.json``. A decision's distance is how many sigmas the deciding score(s) would have
to move to flip it:

* review      distance < 1 sigma  -> reported as Needs Review
* borderline  1 <= distance < 2
* clear       distance >= 2

The bands are provisional: sigma comes from the same 5 photos the thresholds were set on.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SIGMA_FILE = Path(__file__).with_name("noise_sigma.json")
REVIEW, BORDERLINE, CLEAR = "review", "borderline", "clear"


@dataclass(frozen=True)
class Sigma:
    edge_score: float
    edge_coverage: float
    erased_score: float
    erased_coverage: float


def load_sigma(path: Path | str = SIGMA_FILE) -> Sigma:
    s = json.loads(Path(path).read_text())["sigma"]
    return Sigma(s["edge_score"], s["edge_coverage"], s["erased_score"], s["erased_coverage"])


def distance(status: str, score: float, coverage: float, erased_score: float | None,
             erased_coverage: float | None, th, sig: Sigma) -> float:
    """Sigmas the deciding scores must move to flip ``status`` (one of the pipeline's statuses).

    present:     flips if any edge margin drops below 0, or if the erase check's scores both reach
                 their lines (then it would be unconfirmed): the nearest of those counts.
    missing:     flips only if every failing edge check rises to its line: the largest deficit counts.
    unconfirmed: flips if either erased score drops below its line: the smaller margin counts.
    """
    if status not in ("present", "missing", "unconfirmed"):
        return 0.0                      # suspect and the like: already a review outcome
    m_s = (score - th.edge_score) / sig.edge_score
    m_c = (coverage - th.edge_coverage) / sig.edge_coverage
    if status == "missing":
        return max((-m for m in (m_s, m_c) if m < 0), default=0.0)
    if erased_score is None or erased_coverage is None:
        return min(m_s, m_c)
    e_s = (erased_score - th.erased_score) / sig.erased_score
    e_c = (erased_coverage - th.erased_coverage) / sig.erased_coverage
    if status == "unconfirmed":
        return min(e_s, e_c)
    # both erased scores already over their lines: presence rests on appearance alone -> distance 0
    to_unconfirmed = max((-m for m in (e_s, e_c) if m < 0), default=0.0)
    return min(m_s, m_c, to_unconfirmed)


def word(d: float) -> str:
    return REVIEW if d < 1.0 else BORDERLINE if d < 2.0 else CLEAR
