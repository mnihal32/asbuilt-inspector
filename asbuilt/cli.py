"""Command line.

    python -m asbuilt inspect <folder>            # any case folder, either naming layout
    python -m asbuilt report --data ../data       # the full submission report (this dataset)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import cv2

from . import combine as C
from .dataset import discover_cases
from .evaluate import stress_test
from .evaluation import evaluate
from .measure import displacement_demo, pick_demo_part, pixels_per_mm
from .pipeline import Inspector
from .report import (brief, cad_image, group_flagged, layout_cases, ncr_example, photo_block, render,
                     short_name, write_json)
from .validation import Issue, validate_case

OUTCOME_BGR = {C.PRESENT: (94, 225, 155), C.MISSING: (82, 74, 255), C.NEEDS_REVIEW: (30, 178, 255)}


def annotate(insp: Inspector, res, real):
    """Generic annotated image: CAD | photo, outlines coloured by result."""
    def draw(img, use_shift):
        out = img.copy()
        for p in res.parts:
            if p.outcome == C.NOT_INSPECTABLE:
                continue
            t = insp.templates[p.name]
            cnts, _ = cv2.findContours(t.region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            sx, sy = (p.shift or (0, 0)) if use_shift else (0, 0)
            off = (t.bbox[0] + sx, t.bbox[1] + sy)
            thick = max(2, int(insp.params["diag"] / 900))
            cv2.drawContours(out, cnts, -1, (48, 14, 0), thick * 3, offset=off)
            cv2.drawContours(out, cnts, -1, OUTCOME_BGR[p.outcome], thick, offset=off)
            if p.outcome != C.PRESENT:
                cv2.putText(out, short_name(p.name), (t.bbox[0] + sx, max(t.bbox[1] + sy - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, insp.params["diag"] / 3000, OUTCOME_BGR[p.outcome], thick, cv2.LINE_AA)
        return out
    return cv2.hconcat([draw(insp.cad, False), draw(real, True)])


def screen_cases(cases) -> tuple[list, dict[str, list[dict]]]:
    """Validate each case's mask and part list before inspecting it. Warnings are printed; a case with an
    error is skipped. Returns (cases to inspect, {case name: issues}) so the issues go into results.json."""
    kept, checks = [], {}
    for case in cases:
        try:
            issues = validate_case(case)
        except (ValueError, OSError) as e:      # a file that cannot be decoded: skip this case, keep going
            issues = [Issue("error", "unreadable_input", str(e))]
        checks[case.name] = [{"level": i.level, "code": i.code, "message": i.message} for i in issues]
        for i in issues:
            print(f"  {case.name}: {i.level} {i.code}: {i.message}")
        if any(i.level == "error" for i in issues):
            print(f"  {case.name}: skipped (input errors above)")
        else:
            kept.append(case)
    return kept, checks


def cmd_inspect(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_results = []
    cases, checks = screen_cases(discover_cases(a.folder))
    for case in cases:
        insp = Inspector(case, use_deep=a.deep)
        print(f"{case.name}: {len(insp.visible)} of {len(case.parts)} parts visible in the CAD view"
              f"{'' if insp.dino else ' (appearance model off)'}")
        for photo in case.real_paths:
            real = case.load_real(photo, (insp.w, insp.h))
            res = insp.inspect(photo, real)
            all_results.append(res)
            c = res.outcome_counts()
            print(f"  {photo.name}: " + ", ".join(f"{o.lower()} {n}" for o, n in c.items()) + f"  ({res.seconds}s)")
            for p in res.parts:
                if p.outcome in (C.MISSING, C.NEEDS_REVIEW):
                    print(f"    {p.outcome.upper():12s} {p.name}  ({p.certainty}, {p.distance_sigma} sigma) {brief(p)}")
            img = annotate(insp, res, real)
            scale = 2400 / img.shape[1]
            cv2.imwrite(str(out / f"{case.name.replace('/', '_')}_{photo.stem}.jpg"),
                        cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    write_json(all_results, out / "results.json", {"input_checks": checks})
    print(f"Wrote {out / 'results.json'} and annotated images to {out}/")
    return 0


FINDINGS = [
    "<b>Part ids live in the mask's red channel</b>. The channel is detected automatically, and both file-naming schemes (<i>_Real/_CAD/_Mask</i> and <i>BG/FG/Mask</i>) are read.",
    "<b>Hidden parts leak into the mask as render speckle</b> (1–2 px fragments). Taken at face value they would turn {hidden} hidden parts into false \"missing\" reports; a morphological opening plus a minimum solid size removes them.",
    "<b>The CAD render is false-coloured</b> (yellow bolts, pink plate), so colour cannot be compared. The main signal is shape only: edge direction along the outline.",
    "<b>The mask is near, not on, the photo</b>: about {off} px offset and {scale}% scale. A global fit plus a small per-part search absorbs it. The fit itself moves by up to 17 px between copies of one photo; that wobble is measured, not hidden.",
    "<b>A matching outline is not always the part's</b>: thin side fasteners seen edge-on lie along the box silhouette, so the box's edges match them even with the part erased. Every found outline is re-checked with its part erased; if it survives, the part goes to review.",
    "<b>Certainty comes from measured noise, not a formula</b>: each score wobbles by a measured σ when nothing changes (copies of one photo, small shifts, blur, JPEG). A call less than 1σ from its line goes to review: the TestImage3 scribble is one. A second, independent inspector (contrast and shape against bare-surface spots) runs on every part; a Present call it sees as missing goes to review.",
]
LIMITS = [
    "<b>Development set only.</b> Every threshold and the noise σ were set on these {n} photos. There is no held-out photo, so the counts on this page describe these photos, not future ones.",
    "<b>The answer key is a visual judgement</b> (provisional). Clear-cut labels are scored; the 3 judgement calls are shown apart; one uncertain part (Hex head .003) is never scored.",
    "<b>Edge-on side fasteners can't be confirmed from one view</b>: their outline survives erasing them, so they go to review. A second view or depth would settle them.",
    "<b>The alignment moves up to 17 px</b> when one area of a photo is edited (docs/ALIGNMENT_WOBBLE.md). The certainty bands include that wobble; it is not fixed.",
    "<b>The second-opinion inspector is weak on face-on fasteners</b>: by shape alone it cannot separate an empty hole from a bolt head, and its synthetic test failed its own control (docs/STEP4_RESULTS.md). So it can only send a Present call to review, never decide one; on these photos it never had to.",
]


def cmd_report(a) -> int:
    if "/USER/" in a.repo:
        sys.exit("--repo still holds the USER placeholder: pass the real repository URL, or leave it out.")
    t_all = time.time()
    data = Path(a.data)
    key_path = Path(a.key)
    gt = ({(r["case"], r["photo"], r["part"]): r for r in json.loads(key_path.read_text())["rows"]}
          if key_path.exists() else {})
    notes_path = key_path.with_name("photo_notes.json")
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results, ctx, ev_rows, scored = [], {}, [], []
    def cases_in(d):
        try:
            return discover_cases(d)
        except FileNotFoundError:          # a folder without a case (e.g. the data root)
            return []
    kept, checks = screen_cases([c for d in [data, *sorted(x for x in data.iterdir() if x.is_dir())]
                                 for c in cases_in(d)])
    found = {c.name: c for c in kept}
    if not found:
        sys.exit(f"No inspection case without input errors found in {data} or its subfolders.")
    page1, grid = layout_cases({n: len(c.real_paths) for n, c in found.items()})
    cases = {}
    for name in [page1] + sorted(n for n in found if n != page1):
        case = found[name]
        insp = Inspector(case, use_deep=a.deep)
        cases[name] = insp
        blocks = []
        for photo in case.real_paths:
            real = case.load_real(photo, (insp.w, insp.h))
            res = insp.inspect(photo, real)
            results.append(res)
            rows = [{"case": name, "photo": photo.name, "part": p.name, "outcome": p.outcome,
                     "expected_outcome": g["expected_outcome"], "scored_in": g["scored_in"]}
                    for p in res.parts if (g := gt.get((name, photo.name, p.name)))]
            scored += rows
            items = []
            for r in rows:
                if r["scored_in"] not in ("primary", "secondary"):
                    continue
                o, e = r["outcome"], r["expected_outcome"]
                tag = ("ok" if o == e else "review" if o == C.NEEDS_REVIEW else "missed" if e == C.MISSING
                       else "false")
                if o != C.PRESENT or e != C.PRESENT:
                    items.append({"name": short_name(r["part"]), "tag": tag, "outcome": o, "expected": e,
                                  "judgement": r["scored_in"] == "secondary"})
            judged = [r for r in rows if r["scored_in"] in ("primary", "secondary")]
            label = "original" if res.label == "Original photo" else res.label
            ev_rows.append({"photo": f"{name} · {label}", "flags": items,
                            "correct": sum(r["outcome"] == r["expected_outcome"] for r in judged), "total": len(judged),
                            "ok": not any(i["tag"] in ("false", "missed") for i in items)})
            width = 720 if name == page1 and page1 != grid else 470
            b = photo_block(insp, res, real, width)
            if name == page1 and page1 == grid and photo == case.real_paths[0]:
                ctx["_page1_block"] = photo_block(insp, res, real, 720)
            b["edit"] = notes.get(name, {}).get(photo.name, "")
            blocks.append(b)
            print(f"{name} {res.label}: {res.outcome_counts()}  ({res.seconds}s)")
        ctx[name] = {"name": name, "cad_img": cad_image(insp, 720 if name == page1 and page1 != grid else 470),
                     "photos": blocks, "n_visible": len(insp.visible), "n_parts": len(case.parts)}

    evaluation = dict(evaluate(scored), rows=ev_rows, n_photos=len(ev_rows)) if gt else None

    stress_rows = []
    if not a.skip_stress:
        for name, insp in cases.items():
            photo = insp.case.real_paths[0]
            absent = {p for (c, ph, p), g in gt.items() if c == name and ph == photo.name
                      and g["expected_outcome"] == C.MISSING}
            stress_rows += stress_test(insp, photo, absent)
            print(f"stress {name}: done")
    stress = {"n": len(stress_rows), "caught": sum(r["outcome"] == C.MISSING for r in stress_rows),
              "linked": sum(len(r["linked_flags"]) for r in stress_rows),
              "false_alarms": sum(len(r["false_alarms"]) for r in stress_rows),
              "review": [short_name(r["part"]) for r in stress_rows if r["outcome"] == C.NEEDS_REVIEW],
              "review_edge_on": [short_name(r["part"]) for r in stress_rows
                                 if r["outcome"] == C.NEEDS_REVIEW and r["status"] == "unconfirmed"],
              "review_noise": [short_name(r["part"]) for r in stress_rows
                               if r["outcome"] == C.NEEDS_REVIEW and r["status"] != "unconfirmed"],
              "misses": [short_name(r["part"]) for r in stress_rows if r["outcome"] == C.PRESENT],
              "rows": stress_rows}

    g_insp = cases[grid]
    first = next(r for r in results if r.case == grid)
    target = pick_demo_part(g_insp, among={p.name for p in first.parts if p.outcome == C.PRESENT})
    demo, ps2 = None, None
    if target:
        k = max(10, round(0.011 * g_insp.params["diag"]))           # scales with resolution: 55 px here
        demo = displacement_demo(g_insp, g_insp.case.real_paths[0], target,
                                 [(k, 0), (0, round(1.5 * k)), (-round(1.25 * k), -round(1.25 * k))],
                                 pixels_per_mm(g_insp.visible))
        ps2 = {"target_short": short_name(target), "size_px": demo["target_size_px"], "ppm": demo["px_per_mm"],
               "n_noise": demo["n_noise_parts"], "noise_px_median": demo["noise_px_median"],
               "noise_px_max": demo["noise_px_max"], "noise_pct_median": demo["noise_pct_median"],
               "noise_pct_max": demo["noise_pct_max"], "size_meas": f"×{demo['size_measured']:.2f}",
               "moves": demo["moves"]}
        print(f"ps2 demo on {short_name(target)}: done")

    blocks = ctx[grid]["photos"]
    n_miss = sum(b["counts"]["missing"] > 0 for b in blocks)
    n_rev = sum(b["counts"]["review"] for b in blocks)
    ctx[grid]["flag_groups"] = group_flagged(blocks)
    ctx[grid]["headline"] = (f"Missing parts in {n_miss} of {len(blocks)} photos · "
                             f"{n_rev} part call{'s' if n_rev != 1 else ''} sent to review")
    al = next(r.alignment for r in results if r.case == grid)
    hidden = sum(1 for r in results[:1] for p in r.parts if p.outcome == C.NOT_INSPECTABLE)
    findings = [f.format(hidden=hidden, off=int(round((al["tx"] ** 2 + al["ty"] ** 2) ** 0.5)),
                         scale=f"{abs(al['scale'] - 1) * 100:.1f}") for f in FINDINGS]
    limits = [l.format(n=len(results)) for l in LIMITS]
    meta = {"name": a.name, "reg": a.reg, "college": a.college, "repo": a.repo,
            "date": dt.date.today().strftime("%d %b %Y")}
    page1_block = ctx.get("_page1_block") or ctx[page1]["photos"][0]
    context = {"meta": meta, "tc2": {"name": page1, "cad_img": cad_image(cases[page1], 720), "photo": page1_block},
               "tc1": ctx[grid], "evaluation": evaluation, "stress": stress, "ps2": ps2,
               "findings": findings, "limits": limits, "ncr": ncr_example(results[0])}
    paths = render(context, out, pdf=not a.no_pdf)
    write_json(results, out / "results.json", {"input_checks": checks, "evaluation": evaluation,
                                                 "stress_test": stress, "part2_demo": demo})
    for k, p in paths.items():
        print(f"{k}: {p} ({p.stat().st_size / 1024:.0f} KB)")
    print(f"total {time.time() - t_all:.0f}s")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="asbuilt", description="As-built vs as-designed part inspection")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="inspect every case in a folder")
    i.add_argument("folder")
    i.add_argument("--out", default="outputs")
    i.add_argument("--deep", action="store_true", help="also run the DINOv2 appearance check (off by default; needs PyTorch). "
                   "A part confirmed by appearance alone goes to review: appearance has no measured noise band")
    r = sub.add_parser("report", help="build the submission report (HTML + PDF + JSON)")
    r.add_argument("--data", default="../data")
    r.add_argument("--key", default="ground_truth/gt.json", help="provisional answer key; scoring is skipped if absent")
    r.add_argument("--out", default="outputs")
    r.add_argument("--name", default="Candidate")
    r.add_argument("--reg", default="")
    r.add_argument("--college", default="VIT Vellore")
    r.add_argument("--repo", default="")
    r.add_argument("--deep", action="store_true", help="also run the DINOv2 appearance check (off by default; see inspect --help)")
    r.add_argument("--no-pdf", action="store_true")
    r.add_argument("--skip-stress", action="store_true")
    a = ap.parse_args(argv)
    return cmd_inspect(a) if a.cmd == "inspect" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
