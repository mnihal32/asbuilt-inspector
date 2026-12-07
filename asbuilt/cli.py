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

from .dataset import discover_cases
from .evaluate import linked_parts, load_key, score_image, stress_test
from .measure import displacement_demo, pixels_per_mm
from .pipeline import MISSING, NOT_VISIBLE, PRESENT, SUSPECT, UNCONFIRMED, Inspector
from .report import cad_image, ncr_example, photo_block, render, short_name, write_json

STATUS_BGR = {PRESENT: (94, 225, 155), MISSING: (82, 74, 255), SUSPECT: (30, 178, 255),
              UNCONFIRMED: (215, 205, 195)}


def annotate(insp: Inspector, res, real):
    """Generic annotated image: CAD | photo, outlines coloured by result."""
    def draw(img, use_shift):
        out = img.copy()
        for p in res.parts:
            if p.status == NOT_VISIBLE:
                continue
            t = insp.templates[p.name]
            cnts, _ = cv2.findContours(t.region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            sx, sy = (p.shift or (0, 0)) if use_shift else (0, 0)
            off = (t.bbox[0] + sx, t.bbox[1] + sy)
            thick = max(2, int(insp.params["diag"] / 900))
            cv2.drawContours(out, cnts, -1, (48, 14, 0), thick * 3, offset=off)
            cv2.drawContours(out, cnts, -1, STATUS_BGR[p.status], thick, offset=off)
            if p.status != PRESENT:
                cv2.putText(out, short_name(p.name), (t.bbox[0] + sx, max(t.bbox[1] + sy - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, insp.params["diag"] / 3000, STATUS_BGR[p.status], thick, cv2.LINE_AA)
        return out
    return cv2.hconcat([draw(insp.cad, False), draw(real, True)])


def cmd_inspect(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    all_results = []
    for case in discover_cases(a.folder):
        insp = Inspector(case, use_deep=not a.no_deep)
        print(f"{case.name}: {len(insp.visible)} of {len(case.parts)} parts visible in the CAD view"
              f"{'' if insp.dino else ' (appearance model off)'}")
        for photo in case.real_paths:
            real = case.load_real(photo, (insp.w, insp.h))
            res = insp.inspect(photo, real)
            all_results.append(res)
            c = res.counts()
            print(f"  {photo.name}: present {c[PRESENT]}, missing {c[MISSING]}, suspect {c[SUSPECT]}, "
                  f"unconfirmed {c[UNCONFIRMED]}, not visible {c[NOT_VISIBLE]}  ({res.seconds}s)")
            for p in res.parts:
                if p.status in (MISSING, SUSPECT, UNCONFIRMED):
                    print(f"    {p.status.upper():8s} {p.name}  ({p.confidence:.0%}) {p.reason}")
            img = annotate(insp, res, real)
            scale = 2400 / img.shape[1]
            cv2.imwrite(str(out / f"{case.name.replace('/', '_')}_{photo.stem}.jpg"),
                        cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    write_json(all_results, out / "results.json")
    print(f"Wrote {out / 'results.json'} and annotated images to {out}/")
    return 0


FINDINGS = [
    "<b>Part ids live in the mask's red channel</b>. The channel is detected automatically, and both file-naming schemes (<i>_Real/_CAD/_Mask</i> and <i>BG/FG/Mask</i>) are read.",
    "<b>Hidden parts leak into the mask as render speckle</b> (1–2 px fragments). Taken at face value they would turn {hidden} hidden parts into false \"missing\" reports; a morphological opening plus a minimum solid size removes them.",
    "<b>The CAD render is false-coloured</b> (yellow bolts, pink plate), so colour cannot be compared. The first signal is shape only: edge direction along the outline.",
    "<b>Raw DINOv2 similarity is not comparable across parts</b>: an untouched edge-on nut scored lower than a tampered head. Against <i>identical parts in the same photo</i> the tampered heads stand out (about 0.7× their siblings; untouched parts stay above 0.85×).",
    "<b>The mask is near, not on, the photo</b>: about {off} px offset and {scale}% scale. A global fit plus a small per-part search absorbs it.",
    "<b>A matching outline is not always the part's</b>: thin side fasteners seen edge-on lie along the box silhouette, so the box's edges match them even with the part erased. Every found outline is now re-checked with its part erased; if it survives, the part is <i>unconfirmed</i>, not present.",
]
LIMITS = [
    "Thin, edge-on parts lying along the box silhouette can't be confirmed from one view: their outline survives erasing them. They are reported unconfirmed, not present; a second view or depth would settle them.",
    "Confidence values are calibrated on {n} photos only. A production threshold needs a larger labelled set; the synthetic generator here can produce it.",
    "The appearance check needs at least three identical parts in view. Unique parts are judged on their outline alone; a reference photo of a good unit, or a photoreal render, would cover them.",
    "The TestImage3 scribble is judged \"does not match the CAD\", a judgement call. A human reviewer sees it flagged with evidence.",
]


def cmd_report(a) -> int:
    if "/USER/" in a.repo:
        sys.exit("--repo still holds the USER placeholder: pass the real repository URL, or leave it out.")
    t_all = time.time()
    data = Path(a.data)
    key = load_key(Path(a.key))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results, ctx, ev_rows = [], {}, []
    tp = fn = tn = fp = lk = n_judged = 0
    cases = {}
    for name in ("TestCase2", "TestCase1"):
        (case,) = discover_cases(data / name)
        insp = Inspector(case, use_deep=not a.no_deep)
        cases[name] = insp
        blocks = []
        for photo in case.real_paths:
            real = case.load_real(photo, (insp.w, insp.h))
            res = insp.inspect(photo, real)
            results.append(res)
            absent = set(key[name][photo.name]["absent"])
            linked = linked_parts(insp, absent)
            sc = score_image(res, absent, linked)
            tp, fn, tn, fp, lk = tp + sc.tp, fn + sc.fn, tn + sc.tn, fp + sc.fp, lk + sc.lk
            n_judged += sc.n
            flagged = {p.name for p in res.parts if p.status in (MISSING, SUSPECT)}
            items = [{"name": short_name(n), "tag": "ok" if n in absent else "linked" if n in linked else "false"}
                     for n in sorted(flagged)]
            items += [{"name": short_name(n), "tag": "missed"} for n in sorted(absent - flagged)]
            label = "original" if res.label == "Original photo" else res.label
            ev_rows.append({"photo": f"TC{name[-1]} · {label}", "flags": items, "correct": sc.correct,
                            "total": sc.n, "ok": sc.fn == 0 and sc.fp == 0})
            width = 720 if name == "TestCase2" else 470
            b = photo_block(insp, res, real, width)
            b["edit"] = key[name][photo.name].get("why", "")
            blocks.append(b)
            print(f"{name} {res.label}: {res.counts()}  ({res.seconds}s)")
        ctx[name] = {"cad_img": cad_image(insp, 720 if name == "TestCase2" else 470), "photos": blocks,
                     "n_visible": len(insp.visible), "n_parts": len(case.parts)}

    evaluation = {"rows": ev_rows, "n_photos": len(ev_rows), "n_judged": n_judged,
                  "accuracy": round(100 * (tp + tn + lk) / max(n_judged, 1), 1), "caught": tp, "absent": tp + fn,
                  "fp": fp, "linked": lk}

    stress_rows = []
    if not a.skip_stress:
        for name, insp in cases.items():
            photo = insp.case.real_paths[0]
            stress_rows += stress_test(insp, photo, set(key[name][photo.name]["absent"]))
            print(f"stress {name}: done")
    stress = {"n": len(stress_rows), "caught": sum(r["caught"] for r in stress_rows),
              "linked": sum(len(r["linked_flags"]) for r in stress_rows),
              "false_alarms": sum(len(r["false_alarms"]) for r in stress_rows),
              "unconfirmed": [short_name(r["part"]) for r in stress_rows if r["unconfirmed"]],
              "misses": [short_name(r["part"]) for r in stress_rows if not r["caught"] and not r["unconfirmed"]],
              "rows": stress_rows}

    tc1 = cases["TestCase1"]
    ppm = pixels_per_mm(tc1.visible)
    demo = displacement_demo(tc1, tc1.case.real_paths[0], "hex nut style 1 gradeab_iso-7_BRep_1.020",
                             [(40, 0), (0, 60), (-50, -50)], ppm)
    labels = ["40 px right", "60 px down", "50 px left + 50 px up"]
    ps2 = {"ppm": demo["px_per_mm"], "noise_mm": demo["noise_mm"], "size_meas": f"×{demo['size_measured']:.2f}",
           "moves": [dict(m, label=l) for m, l in zip(demo["moves"], labels)]}
    print("ps2 demo: done")

    al = next(r.alignment for r in results if r.case == "TestCase1")
    hidden = sum(1 for r in results[:1] for p in r.parts if p.status == NOT_VISIBLE)
    findings = [f.format(hidden=hidden, off=int(round((al["tx"] ** 2 + al["ty"] ** 2) ** 0.5)),
                         scale=f"{abs(al['scale'] - 1) * 100:.1f}") for f in FINDINGS]
    limits = [l.format(n=len(results)) for l in LIMITS]
    meta = {"name": a.name, "reg": a.reg, "college": a.college, "repo": a.repo,
            "date": dt.date.today().strftime("%d %b %Y")}
    context = {"meta": meta, "tc2": {"cad_img": ctx["TestCase2"]["cad_img"], "photo": ctx["TestCase2"]["photos"][0]},
               "tc1": ctx["TestCase1"], "evaluation": evaluation, "stress": stress, "ps2": ps2,
               "findings": findings, "limits": limits, "ncr": ncr_example(results[0])}
    paths = render(context, out, pdf=not a.no_pdf)
    write_json(results, out / "results.json", {"evaluation": evaluation, "stress_test": stress, "part2_demo": demo})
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
    i.add_argument("--no-deep", action="store_true", help="skip the DINOv2 appearance check")
    r = sub.add_parser("report", help="build the submission report (HTML + PDF + JSON)")
    r.add_argument("--data", default="../data")
    r.add_argument("--key", default="eval/answer_key.json")
    r.add_argument("--out", default="outputs")
    r.add_argument("--name", default="Candidate")
    r.add_argument("--reg", default="")
    r.add_argument("--college", default="VIT Vellore")
    r.add_argument("--repo", default="")
    r.add_argument("--no-deep", action="store_true")
    r.add_argument("--no-pdf", action="store_true")
    r.add_argument("--skip-stress", action="store_true")
    a = ap.parse_args(argv)
    return cmd_inspect(a) if a.cmd == "inspect" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
