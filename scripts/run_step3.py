"""Step 3: classify every listed part in every photo and evaluate against the provisional ground truth.

Writes, under --out (default outputs/step3):
  results.json / results.csv  one row per photo x listed part: contrast features, shape features,
                              margins, outcome, rule and reason (default policy "both"), plus the
                              outcome under each single-check variant
  evaluation.json / .md       counts per variant and tier, the must-keep checklist, the face-on table
  evidence/<case>_<photo>.jpg one panel per measured fastener
  evidence/defects/*.jpg      one panel per Missing / Needs Review fastener

The detector sees only the photo, CAD-view mask and part list. BG_00.png is never used as a
reference when judging a TestImage (it is used only to build the ground truth).

    python scripts/run_step3.py --data ../data
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbuilt.classification import Policy, classify, classify_large  # noqa: E402
from asbuilt.dataset import discover_cases  # noqa: E402
from asbuilt.detection import FEATURES, STRUCT_FEATURES, measure_large_parts, measure_parts  # noqa: E402
from asbuilt.evaluation import evaluate  # noqa: E402
from asbuilt.evidence import fastener_panel, save_jpeg, stack  # noqa: E402
from asbuilt.validation import validate_case  # noqa: E402
from asbuilt.visibility import assess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("contrast", "ring", "core", "both")
HOLES = {("TestCase2", "BG_00.png", "Bolts_M8_1"), ("TestCase2", "BG_00.png", "Bolts_M8_2")}


def rnd(x, n=3):
    return None if x is None else (round(float(x), n) if isinstance(x, (int, float)) else x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="outputs/step3")
    args = ap.parse_args()
    out = Path(args.out)
    gt = {(r["case"], r["photo"], r["part"]): r for r in json.loads((ROOT / "ground_truth/gt.json").read_text())["rows"]}
    results = []

    for case_dir in sorted(p for p in Path(args.data).iterdir() if p.is_dir()):
        (case,) = discover_cases(case_dir)
        errors = [i for i in validate_case(case) if i.level == "error"]
        if errors:
            sys.exit(f"{case_dir.name}: validation failed: {errors}")
        labels = case.load_mask()
        vis = assess(labels, case.parts)
        cad = case.load_cad()
        for photo_path in case.real_paths:
            photo = case.load_real(photo_path, (labels.shape[1], labels.shape[0]))
            ms = {m.part: m for m in measure_parts(photo, labels, vis)}
            lms = {lm.part: lm for lm in measure_large_parts(photo, labels, vis)}
            panels = []
            for v in vis:
                key = (case_dir.name, photo_path.name, v.name)
                g = gt[key]
                m, lm = ms.get(v.name), lms.get(v.name)
                if lm is not None:
                    d = classify_large(v, lm)
                    variants = {k: d.outcome for k in VARIANTS}
                else:
                    d = classify(v, m, Policy("both"))
                    variants = {k: classify(v, m, Policy(k)).outcome for k in VARIANTS}
                row = {"case": key[0], "photo": key[1], "part": key[2], "visibility": v.status,
                       "expected_outcome": g["expected_outcome"], "certainty": g["certainty"], "scored_in": g["scored_in"],
                       "outcome": d.outcome, "rule": d.rule, "reason": d.reason,
                       "ring_state": d.ring_state, "core_state": d.core_state,
                       **{f"outcome_{k}": variants[k] for k in VARIANTS}}
                if m is not None:
                    row.update(parent=m.parent, tol_px=m.tol_px, n_null=m.n_null, bg_share=rnd(m.bg_share),
                               face_on=m.structure.get("face_on"), solidity=m.structure.get("solidity"),
                               aspect=m.structure.get("aspect"), circularity=m.structure.get("circularity"))
                    for k in FEATURES:
                        row[k], row["z_" + k], row["margin_" + k] = rnd(m.features[k], 4), rnd(m.z[k], 2), rnd(m.margin[k], 2)
                    if m.structure.get("face_on"):
                        row.update(edge_ring_pos=rnd(m.structure["edge_ring_pos"]),
                                   edge_ring_consistency=rnd(m.structure["edge_ring_consistency"]),
                                   core_ratio=rnd(m.structure["core_ratio"]), ring_fitted=m.structure["ring_fitted"],
                                   ring_dx_px=rnd(m.structure["ring_dx"], 1), ring_dy_px=rnd(m.structure["ring_dy"], 1))
                        for k in STRUCT_FEATURES:
                            row["z_" + k], row["margin_" + k] = rnd(m.z[k], 2), rnd(m.margin[k], 2)
                    panel = fastener_panel(photo, cad, labels, m, v, d, g)
                    panels.append(panel)
                    if d.outcome in ("Missing", "Needs Review"):
                        save_jpeg(out / "evidence/defects" / f"{key[0]}_{Path(key[1]).stem}_{key[2]}.jpg".replace(" ", "_"), panel, 85)
                if lm is not None:
                    row.update(outline_support=rnd(lm.support), margin_outline=rnd(lm.margin, 2), outline_radius_px=lm.radius_px)
                results.append(row)
            if panels:
                save_jpeg(out / "evidence" / f"{case_dir.name}_{photo_path.stem}.jpg", stack(panels), 80)
            print(f"{case_dir.name}/{photo_path.name}: done")

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    cols = sorted({k for r in results for k in r}, key=lambda k: (k not in results[0], list(results[0]).index(k) if k in results[0] else 0, k))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(results)

    ev = {k: evaluate([{**r, "outcome": r[f"outcome_{k}"]} for r in results]) for k in VARIANTS}
    (out / "evaluation.json").write_text(json.dumps(ev, indent=1))
    write_markdown(out / "evaluation.md", results, ev)
    print((out / "evaluation.md").read_text())


def write_markdown(path: Path, results: list[dict], ev: dict) -> None:
    L = ["# Step 3 evaluation (provisional ground truth; development-set results)", "",
         "Counts only. Primary = visual_clear labels; secondary = visual-judgement rows; excluded rows are never scored.",
         "The edge-ring and inner-texture checks were proposed after looking at the two empty TestCase2 holes, "
         "so the outcome on those two holes is **not independent validation**.", "",
         "## Variants (primary tier)", "",
         "| Variant | Rows | Correct | Missing found | Missed as Present | False Missing | Needs Review |", "|---|---|---|---|---|---|---|"]
    for k, e in ev.items():
        p = e["primary"]
        L.append(f"| {k} | {p['n']} | {p['correct']} | {p['missing_found']} of {p['missing_expected']} | "
                 f"{p['missed_as_present']} | {p['false_missing']} | {p['needs_review']} |")
    L += ["", "## Secondary (visual-judgement) rows", "", "| Photo | Part | Expected | " + " | ".join(ev) + " |",
          "|---|---|---|" + "---|" * len(ev)]
    for r in results:
        if r["scored_in"] == "secondary":
            L.append(f"| {r['photo']} | {r['part']} | {r['expected_outcome']} | " + " | ".join(r[f'outcome_{k}'] for k in ev) + " |")
    L += ["", "## Face-on parts: each shape check on its own", "",
          "| Photo | Part | Expected | Ring pos | Ring consistency margin | Ring state | Core margin | Core state | contrast | ring | core | both |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r.get("face_on"):
            flag = " *" if (r["case"], r["photo"], r["part"]) in HOLES else ""
            L.append(f"| {r['photo']} | {r['part']}{flag} | {r['expected_outcome']} | {r.get('edge_ring_pos')} | "
                     f"{r.get('margin_edge_ring_consistency')} | {r['ring_state']} | {r.get('margin_core_ratio')} | {r['core_state']} | "
                     + " | ".join(r[f"outcome_{k}"] for k in VARIANTS) + " |")
    L += ["", "\\* empty TestCase2 hole: the shape checks were designed after seeing it, so this row is not independent.", "",
          "## Must-keep checklist (default policy: both)", ""]

    def get(case, photo, part):
        return next(r for r in results if (r["case"], r["photo"], r["part"]) == (case, photo, part))
    T1, H = "TestCase1", "hex nut style 1 gradeab_iso-7_BRep_1."
    checks = [("TestImage erased head .021 -> Missing", get(T1, "BG_00_TestImage.png", H + "021"), "Missing"),
              ("TestImage erased large_washer_1 -> Missing", get(T1, "BG_00_TestImage.png", "large_washer_1"), "Missing"),
              ("TestImage2 rotated head .021 -> Present", get(T1, "BG_00_TestImage2.png", H + "021"), "Present"),
              ("TestImage2 washer under it -> Present", get(T1, "BG_00_TestImage2.png", "large_washer_1"), "Present"),
              ("TestImage3 scribbled head .017 -> Needs Review", get(T1, "BG_00_TestImage3.png", H + "017"), "Needs Review")]
    for name, r, want in checks:
        L.append(f"- [{'x' if r['outcome'] == want else ' '}] {name}: got **{r['outcome']}** ({r['rule']})")
    tc1 = [r for r in results if r["case"] == T1 and r["scored_in"] == "primary" and r["expected_outcome"] == "Present"
           and r["part"] != "box"]
    from collections import Counter
    c = Counter(r["outcome"] for r in tc1)
    L.append(f"- [{'x' if c.get('Missing', 0) == 0 and c.get('Needs Review', 0) == 0 else ' '}] TC1 present fasteners "
             f"({len(tc1)} rows over 4 photos): " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    for key in sorted(HOLES):
        r = get(*key)
        L.append(f"- TC2 {key[2]} (empty hole, not independent): got **{r['outcome']}** ({r['rule']})")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
