"""Classification: turn the evidence for one part into an outcome and a reason.

Four outcomes: Present, Missing, Needs Review, Not Inspectable. When evidence is
missing or the checks disagree, the answer is Needs Review, never a guess.

"Margin > 0" always means: beyond the 97.5th percentile of the part's own
bare-surface null spots in the same photo (see detection.py). Apart from the
fixed bands in structure.py (from hexagon geometry) and ``silhouette_max_bg``,
there are no thresholds here, and none was fitted to the labels.

Rules for fastener-sized parts, first match wins:

R1  not inspectable from this view                       -> Not Inspectable
R2  null statistics missing (too few bare-surface spots)  -> Needs Review
R3  search region more than ``silhouette_max_bg`` background in the mask
    (part on the object's outline; whatever is behind shows through) -> Needs Review
R4  gradient and intensity spread both within the bare-surface range -> Missing
    (brightness/darkness shares are left out here: Step 2 showed they follow
    lighting gradients across the surface)
R5  gradient within range, but spread/brightness/darkness beyond      -> Needs Review
R6  footprint not seen face-on (washer ring, side view): texture beyond bare surface -> Present
R7  face-on footprint: structure checks, per ``Policy.structure``:
      "both"     head-like ring + textured centre -> Present
                 ring inside the head outline + smooth centre -> Missing (empty opening)
                 anything else (disagreement, inconsistent ring) -> Needs Review
      "ring", "core", "contrast": single-check variants, used only to evaluate each check alone.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .detection import LargeMeasurement, Measurement
from .structure import HEAD_BAND
from .visibility import PartVisibility

OUTCOMES = ("Present", "Missing", "Needs Review", "Not Inspectable")


@dataclass(frozen=True)
class Policy:
    structure: str = "both"          # both | ring | core | contrast
    silhouette_max_bg: float = 0.2   # geometric: shared data has 0.00 or >= 0.35, nothing between


@dataclass(frozen=True)
class Decision:
    part: str
    outcome: str
    rule: str
    reason: str
    ring_state: str = ""     # head | inside | outside | inconsistent | n/a
    core_state: str = ""     # textured | smooth | n/a


def _f(x: float) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{x:+.1f}"


def ring_state(m: Measurement) -> str:
    pos = m.structure.get("edge_ring_pos", float("nan"))
    cons = m.margin.get("edge_ring_consistency", float("nan"))
    if math.isnan(pos) or math.isnan(cons):
        return "inconsistent"
    if cons <= 0:
        return "inconsistent"
    if HEAD_BAND[0] <= pos <= HEAD_BAND[1]:
        return "head"
    return "inside" if pos < HEAD_BAND[0] else "outside"


def core_state(m: Measurement) -> str:
    c = m.margin.get("core_ratio", float("nan"))
    return "n/a" if math.isnan(c) else ("textured" if c > 0 else "smooth")


def classify(v: PartVisibility, m: Measurement | None, policy: Policy = Policy()) -> Decision:
    if not v.inspectable:
        why = "no pixels in the mask (hidden in this view)" if v.status == "not_in_view" else \
            f"only edge fragments in the mask ({v.raw_px} px in {v.pieces} pieces, no solid region)"
        return Decision(v.name, "Not Inspectable", "R1", why, "n/a", "n/a")
    if m is None:
        return Decision(v.name, "Needs Review", "R2", "no measurement available for this part", "n/a", "n/a")

    g, s = m.margin.get("grad_ratio", float("nan")), m.margin.get("spread_ratio", float("nan"))
    b, d = m.margin.get("bright_frac", float("nan")), m.margin.get("dark_frac", float("nan"))
    if any(math.isnan(x) for x in (g, s, b, d)):
        return Decision(v.name, "Needs Review", "R2", f"too few bare-surface spots to judge ({m.n_null})", "n/a", "n/a")
    if m.bg_share > policy.silhouette_max_bg:
        return Decision(v.name, "Needs Review", "R3",
                        f"part sits on the object's outline: {m.bg_share:.0%} of its search region is background, "
                        "so what is behind the object shows through", "n/a", "n/a")
    contrast = f"gradient margin {_f(g)}, spread {_f(s)}, bright {_f(b)}, dark {_f(d)} vs {m.n_null} bare-surface spots"
    if g <= 0 and s <= 0:
        return Decision(v.name, "Missing", "R4", f"indistinguishable from bare surface ({contrast})", "n/a", "n/a")
    if g <= 0:
        return Decision(v.name, "Needs Review", "R5",
                        f"no texture beyond bare surface, only a brightness/spread difference ({contrast})", "n/a", "n/a")

    face_on = bool(m.structure.get("face_on"))
    if not face_on or policy.structure == "contrast":
        tag = "footprint not seen face-on, no shape check applies" if not face_on else "shape checks not used"
        return Decision(v.name, "Present", "R6", f"texture beyond bare surface ({contrast}); {tag}", "n/a", "n/a")

    rs, cs = ring_state(m), core_state(m)
    pos = m.structure.get("edge_ring_pos", float("nan"))
    shape = (f"edge ring at {pos:.2f} x expected radius ({rs}, consistency margin {_f(m.margin.get('edge_ring_consistency'))}); "
             f"centre {cs} (inner-texture margin {_f(m.margin.get('core_ratio'))})")
    if policy.structure == "ring":
        outcome = {"head": "Present", "inside": "Missing"}.get(rs, "Needs Review")
    elif policy.structure == "core":
        outcome = {"textured": "Present", "smooth": "Missing"}.get(cs, "Needs Review")
    else:
        if rs == "head" and cs == "textured":
            outcome = "Present"
        elif rs == "inside" and cs == "smooth":
            outcome = "Missing"
        else:
            outcome = "Needs Review"
    lead = {"Present": "head-shaped", "Missing": "empty opening, not a head",
            "Needs Review": "shape checks disagree or are inconclusive"}[outcome]
    return Decision(v.name, outcome, f"R7-{policy.structure}", f"{lead}: {shape}; {contrast}", rs, cs)


def classify_large(v: PartVisibility, lm: LargeMeasurement | None) -> Decision:
    if lm is None or math.isnan(lm.margin):
        return Decision(v.name, "Needs Review", "L2", "outline check could not be computed", "n/a", "n/a")
    text = (f"photo edges within {lm.radius_px} px of {lm.support:.0%} of the mask outline; "
            f"margin {lm.margin:+.1f} vs {lm.n_null} shifted copies of the outline")
    if lm.margin > 0:
        return Decision(v.name, "Present", "L1", f"outline matches the photo ({text})", "n/a", "n/a")
    return Decision(v.name, "Needs Review", "L1", f"outline not clearly matched ({text})", "n/a", "n/a")
