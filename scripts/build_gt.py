"""Build ground_truth/gt.json (one row per image x listed part) and a review table.

Sources, kept apart in every row:
* visibility  - measured: the mask rule in asbuilt/visibility.py
* edit share  - measured: share of the part's pixels that differ from BG_00.png
                (max channel difference > 30 grey levels), TestImages only
* label       - human: ground_truth/visual_labels.json

Rules (the script stops with an error if one is broken):
* every inspectable part of an original photo has a human label;
* a TestImage part with >= 1% of its pixels edited must have its own human label;
  otherwise it inherits the original photo's label;
* human labels may only be given to inspectable parts.

    python scripts/build_gt.py --data ../data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbuilt.dataset import discover_cases  # noqa: E402
from asbuilt.visibility import assess  # noqa: E402

EDIT_DIFF = 30        # grey levels: a pixel counts as edited above this
EDIT_SHARE = 0.01     # a part needs its own label at or above this share of edited pixels
SCORED_IN = {"visual_clear": "primary", "visual_judgement": "secondary", "uncertain": "none"}
# The outcome the classifier should produce for each human label (None = excluded from scoring).
EXPECTED = {"present": "Present", "missing": "Missing", "occluded": "Needs Review", "uncertain": None}
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    args = ap.parse_args()
    spec = json.loads((ROOT / "ground_truth/visual_labels.json").read_text())
    review_status = spec.get("review_status", "pending")
    rows, errors = [], []

    for case_name, photos in spec["cases"].items():
        (case,) = discover_cases(Path(args.data) / case_name)
        labels = case.load_mask()
        size = (labels.shape[1], labels.shape[0])
        vis = assess(labels, case.parts)
        inspectable = {v.name for v in vis if v.inspectable}
        original = next(p for p in case.real_paths if "testimage" not in p.name.lower())
        base = case.load_real(original, size).astype(np.int16)
        base_labels = photos[original.name]

        for photo in case.real_paths:
            explicit = photos.get(photo.name, {})
            for name in set(explicit) - inspectable:
                errors.append(f"{case_name}/{photo.name}: label given for non-inspectable part '{name}'")
            img = case.load_real(photo, size).astype(np.int16)
            edited = np.abs(img - base).max(axis=2) > EDIT_DIFF if photo != original else None

            for v in vis:
                row = {"case": case_name, "photo": photo.name, "part": v.name, "stencil": v.value,
                       "visibility": v.status, "solid_px": v.largest_solid_px}
                if not v.inspectable:
                    row.update(label=None, certainty="measured", scored_in="none", source="mask rule",
                               expected_outcome="Not Inspectable",
                               basis=("no pixels in the mask" if v.status == "not_in_view" else
                                      f"only edge fragments: {v.raw_px} px in {v.pieces} pieces, largest solid core {v.largest_solid_px} px"))
                    rows.append(row)
                    continue
                share = None
                if edited is not None:
                    share = float(edited[v.full_mask(labels.shape)].mean())
                    row["edited_share"] = round(share, 3)
                if v.name in explicit:
                    entry, source = explicit[v.name], "human label for this photo"
                elif photo == original:
                    errors.append(f"{case_name}/{photo.name}: inspectable part '{v.name}' has no label")
                    continue
                elif share is not None and share >= EDIT_SHARE:
                    errors.append(f"{case_name}/{photo.name}: '{v.name}' is {share:.1%} edited but has no label of its own")
                    continue
                else:
                    entry, source = base_labels[v.name], f"inherited from {original.name} (pixels {share:.1%} edited)"
                row.update(label=entry["label"], certainty=entry["certainty"], scored_in=SCORED_IN[entry["certainty"]],
                           source=source, basis=entry["basis"], expected_outcome=EXPECTED[entry["label"]],
                           review_status=review_status)
                if "alternative" in entry:
                    row["alternative"] = entry["alternative"]
                rows.append(row)

    if errors:
        sys.exit("Ground truth not built:\n  " + "\n  ".join(errors))
    out = {"_about": "Built by scripts/build_gt.py from ground_truth/visual_labels.json; do not edit by hand.",
           "review_status": review_status, "rows": rows}
    (ROOT / "ground_truth/gt.json").write_text(json.dumps(out, indent=1))
    write_review(rows, review_status)
    n = {k: sum(r["scored_in"] == k for r in rows) for k in ("primary", "secondary", "none")}
    print(f"gt.json: {len(rows)} rows; primary {n['primary']}, secondary {n['secondary']}, not scored {n['none']}")


def write_review(rows: list[dict], review_status: str) -> None:
    lines = ["# Ground truth for review", "",
             "Generated by `scripts/build_gt.py`. Visibility and edit shares are measured; labels are visual judgements "
             f"by a human-style inspection of crops. Status: **{review_status}**. Only `visual_clear` rows enter the "
             "primary score; `visual_judgement` rows are scored separately; `uncertain` rows are never scored.", "",
             "| Case | Photo | Part | Label | Expected outcome | Certainty | Scored in | Source | Basis |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["visibility"] != "inspectable":
            continue
        alt = f" (alternative: {r['alternative']})" if "alternative" in r else ""
        lines.append(f"| {r['case']} | {r['photo']} | {r['part']} | **{r['label']}** | {r['expected_outcome'] or 'excluded'} | "
                     f"{r['certainty']} | {r['scored_in']} | "
                     f"{r['source']} | {r['basis']}{alt} |")
    lines += ["", "## Not judged (visibility, measured from the mask)", ""]
    seen = set()
    for r in rows:
        key = (r["case"], r["part"])
        if r["visibility"] != "inspectable" and key not in seen:
            seen.add(key)
            lines.append(f"- {r['case']} `{r['part']}`: {r['visibility']}, {r['basis']}")
    (ROOT / "ground_truth/GT_REVIEW.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
