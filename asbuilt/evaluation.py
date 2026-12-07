"""Evaluation: compare outcomes with the provisional ground truth. Counts only, never percentages.

Tiers stay apart:
* primary   - ``visual_clear`` labels; the headline numbers
* secondary - ``visual_judgement`` labels (TestImage2 head and washer, TestImage3 head), reported separately
* excluded  - ``uncertain`` labels and not-inspectable parts: outcome shown, never scored

Error types, worst first: a real defect called Present (``missed_as_present``), a present
part called Missing (``false_missing``). Needs Review is counted on its own, so sending
everything to review cannot look like accuracy.
"""
from __future__ import annotations

from collections import Counter

from .classification import OUTCOMES


def _tier(rows: list[dict]) -> dict:
    conf = {e: Counter() for e in OUTCOMES}
    for r in rows:
        conf.setdefault(r["expected_outcome"], Counter())[r["outcome"]] += 1
    return {
        "n": len(rows),
        "correct": sum(r["outcome"] == r["expected_outcome"] for r in rows),
        "missing_expected": sum(r["expected_outcome"] == "Missing" for r in rows),
        "missing_found": sum(r["expected_outcome"] == "Missing" and r["outcome"] == "Missing" for r in rows),
        "missed_as_present": sum(r["expected_outcome"] == "Missing" and r["outcome"] == "Present" for r in rows),
        "false_missing": sum(r["expected_outcome"] != "Missing" and r["outcome"] == "Missing" for r in rows),
        "needs_review": sum(r["outcome"] == "Needs Review" for r in rows),
        "confusion": {e: dict(c) for e, c in conf.items() if c},
    }


def evaluate(rows: list[dict]) -> dict:
    primary = [r for r in rows if r["scored_in"] == "primary"]
    secondary = [r for r in rows if r["scored_in"] == "secondary"]
    out = {"primary": _tier(primary), "secondary": _tier(secondary),
           "excluded": sum(r["scored_in"] not in ("primary", "secondary") for r in rows)}
    out["secondary"]["rows"] = [{k: r[k] for k in ("case", "photo", "part", "expected_outcome", "outcome")} for r in secondary]
    return out
