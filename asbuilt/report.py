"""Build the inspection report: HTML (interactive) + PDF (for submission) + JSON."""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

from . import combine as C
from .pipeline import SUSPECT, UNCONFIRMED, ImageResult, Inspector
from .visualize import evidence_pair, jpeg_uri, label_anchor, object_view, part_path

HERE = Path(__file__).parent
# template class per outcome (Needs Review reuses the amber dashed style)
DISPLAY = {C.PRESENT: "present", C.MISSING: "missing", C.NEEDS_REVIEW: "review", C.NOT_INSPECTABLE: "not_visible"}
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def short_name(name: str) -> str:
    n = name.replace("hex nut style 1 gradeab_iso-7_BRep_1", "Hex head ")
    return n.replace("_", " ").replace("  ", " ").strip()


def where(t, view) -> str:
    """Rough location of a part inside the object, for plain-language verdicts."""
    x0, y0, x1, y1 = t.bbox
    fx = ((x0 + x1) / 2 - view.x0) / (view.x1 - view.x0)
    fy = ((y0 + y1) / 2 - view.y0) / (view.y1 - view.y0)
    row = "top" if fy < 0.4 else "bottom" if fy > 0.6 else ""
    col = "left" if fx < 0.4 else "right" if fx > 0.6 else ""
    return (f"{row}-{col}" if row and col else row or col or "centre")


def layout_cases(n_photos: dict[str, int]) -> tuple[str, str]:
    """(page-1 case, grid case): page 1 shows the case with the fewest photos (ties: last by name),
    the grid page the one with the most (ties: first by name). One case fills both."""
    names = sorted(n_photos)
    page1 = min(reversed(names), key=lambda c: n_photos[c])
    grid = min(names, key=lambda c: -n_photos[c])
    return page1, grid


def verdict(res: ImageResult) -> tuple[str, str]:
    """Headline over the parts the photo decides; Needs Review ones are named apart."""
    c = res.outcome_counts()
    n_p, n_m, n_r = c[C.PRESENT], c[C.MISSING], c[C.NEEDS_REVIEW]
    tail = f", {n_r} need{'s' if n_r == 1 else ''} review" if n_r else ""
    if n_m == 0:
        return "ok", f"All {n_p} decided parts present{tail}"
    return "bad", f"{n_m} of {n_p + n_m} decided parts missing{tail}"


def brief(p) -> str:
    """One-line evidence for tables (the edge pipeline's full sentence stays in p.reason)."""
    if p.outcome == C.MISSING:
        return (f"No matching outline (edge match {p.edge_score:.2f}, coverage {p.edge_coverage:.0%}); "
                f"{p.certainty}, {p.distance_sigma} sigma from the line")
    if p.outcome == C.NEEDS_REVIEW:
        if p.status == UNCONFIRMED:
            return "Outline still matches with the part erased: its edges belong to what it lies along"
        if p.status == SUSPECT:
            return f"Outline found, but looks {p.appearance_rel:.0%} like its identical parts"
        if p.outcome_rule and ("disagree" in p.outcome_rule or "appearance alone" in p.outcome_rule):
            return p.outcome_rule[0].upper() + p.outcome_rule[1:]
        return f"Edge check said {p.status}, but only {p.distance_sigma} sigma from the line: within measured noise"
    return p.reason


def photo_box(p) -> list[int] | None:
    """Part box in photo coordinates: the CAD-view box moved by the part's measured shift."""
    if not p.bbox:
        return None
    dx, dy = p.shift or (0, 0)
    x0, y0, x1, y1 = p.bbox
    return [int(x0 + dx), int(y0 + dy), int(x1 + dx), int(y1 + dy)]


def shown_certainty(p) -> tuple[str | None, float | None]:
    """(word, sigma) to print next to a part. A Needs Review that comes from the erase check or the
    appearance check is not a distance-to-flip call, so its word would mislead ("clear" on a review row):
    none is shown. Review calls that come from noise keep their word ("review", 0.3 sigma)."""
    if p.outcome == C.NEEDS_REVIEW and p.status in (UNCONFIRMED, SUSPECT):
        return None, None
    return p.certainty, p.distance_sigma


def cause(p) -> str:
    """Why a part is flagged, without photo-specific numbers: the key that groups rows across photos."""
    if p.outcome == C.MISSING:
        return "missing"
    if p.status in (UNCONFIRMED, SUSPECT):
        return p.status
    rule = p.outcome_rule or ""
    return "disagree" if "disagree" in rule else "appearance" if "appearance alone" in rule else "noise"


CAUSE_TEXT = {
    "missing": "No matching outline where the CAD expects the part",
    "unconfirmed": "Outline still matches with the part erased: its edges belong to what it lies along",
    "suspect": "Outline found, but it looks unlike its identical parts",
    "disagree": "The two inspectors disagree (edge pipeline Present, classical check Missing)",
    "appearance": "Present on appearance alone, which has no measured noise band",
    "noise": "Within measured noise of the decision line",
}


def photo_block(insp: Inspector, res: ImageResult, real: np.ndarray, width: int, evidence: bool = True) -> dict:
    view = object_view(insp.labels, width)
    rows = []
    for p in res.parts:
        if p.outcome == C.NOT_INSPECTABLE:
            continue
        t = insp.templates[p.name]
        shift = tuple(p.shift or (0, 0))
        flagged = p.outcome in (C.MISSING, C.NEEDS_REVIEW)
        cert, dist = shown_certainty(p)
        row = {
            "name": p.name, "short": short_name(p.name), "status": DISPLAY[p.outcome], "outcome": p.outcome,
            "cert": cert, "dist": dist, "brief": brief(p), "cause": cause(p),
            "reason": brief(p) if flagged else p.reason, "rule": p.outcome_rule,
            "edge": p.edge_score, "cov": p.edge_coverage, "app": p.appearance,
            "where": where(t, view),
            "path_real": part_path(t, view, shift), "path_cad": part_path(t, view),
            "anchor_real": label_anchor(t, view, shift), "anchor_cad": label_anchor(t, view),
        }
        if evidence and flagged:
            row["ev_cad"], row["ev_real"] = evidence_pair(insp.cad, real, t, shift)
        rows.append(row)
    order = {"missing": 0, "review": 1, "present": 2}
    rows.sort(key=lambda r: (order[r["status"]], r["short"]))
    tone, headline = verdict(res)
    flagged = [r for r in rows if r["status"] in ("missing", "review")]
    by_status = [(s, [r["short"] for r in flagged if r["status"] == s]) for s in ("missing", "review")]
    oc = res.outcome_counts()
    return {
        "flag_lines": [(s, names) for s, names in by_status if names],
        "label": res.label, "photo": res.photo, "img": jpeg_uri(real, view), "w": view.width, "h": view.height,
        "rows": rows, "flagged": flagged, "missing": [r for r in rows if r["status"] == "missing"],
        "counts": {DISPLAY[o]: n for o, n in oc.items()}, "tone": tone, "headline": headline,
        "hidden": [short_name(p.name) for p in res.parts if p.outcome == C.NOT_INSPECTABLE],
        "unconfirmed": [short_name(p.name) for p in res.parts if p.status == UNCONFIRMED],
        "seconds": res.seconds, "alignment": res.alignment,
    }


def group_flagged(blocks: list[dict]) -> list[dict]:
    """One row per (part, result, evidence) across photos, listing each photo with its certainty.
    Missing rows come first; the evidence crops are the first photo's."""
    groups: dict[tuple, dict] = {}
    for b in blocks:
        for r in b["flagged"]:
            key = (r["short"], r["status"], r.get("cause", r["brief"]))
            g = groups.setdefault(key, {k: r.get(k) for k in ("short", "status", "brief", "ev_cad", "ev_real")}
                                  | {"photos": []})
            g["photos"].append({"label": b["label"], "cert": r["cert"], "dist": r["dist"]})
    for (_, _, c), g in groups.items():
        if len(g["photos"]) > 1:
            g["brief"] = CAUSE_TEXT.get(c, g["brief"])     # no single photo's numbers on a shared row
        g["summary"] = _photo_summary(g["photos"])
    order = {"missing": 0, "review": 1}
    return sorted(groups.values(), key=lambda g: order.get(g["status"], 2))


def _sigma(d) -> str:
    return "" if d is None else f" ({d}σ)"


def _photo_summary(photos: list[dict]) -> str:
    """'TestImage3: review (0.3σ)', or 'borderline in 4 photos (1.16–1.9σ)' when every photo agrees."""
    words = {p["cert"] for p in photos}
    if words == {None}:                                  # review calls that carry no certainty word
        return photos[0]["label"] if len(photos) == 1 else f"in {len(photos)} photos"
    if len(photos) > 1 and len(words) == 1:
        ds = [p["dist"] for p in photos if p["dist"] is not None]
        span = "" if not ds else f" ({ds[0]}σ)" if min(ds) == max(ds) else f" ({min(ds)}–{max(ds)}σ)"
        return f"{photos[0]['cert']} in {len(photos)} photos{span}"
    return "; ".join(f"{p['label']}: {p['cert']}{_sigma(p['dist'])}" for p in photos)


def cad_image(insp: Inspector, width: int) -> str:
    return jpeg_uri(insp.cad, object_view(insp.labels, width))


FONT_WEIGHTS = (400, 500, 600)


def font_css() -> str:
    """@font-face rules for static, Latin-subset Rubik weights.

    Static instances (made from the variable font by tools/make_fonts.py) keep
    the PDF small: Chrome embeds a variable font at a non-default weight as one
    drawing per glyph, which tripled the file size.
    """
    rules = []
    for w in FONT_WEIGHTS:
        data = base64.b64encode((HERE / f"assets/fonts/Rubik-{w}.ttf").read_bytes()).decode()
        rules.append(f'@font-face {{ font-family: "Rubik"; font-weight: {w}; font-display: block; '
                     f'src: url(data:font/ttf;base64,{data}) format("truetype"); }}')
    return "\n".join(rules)


def qr_svg(url: str) -> str:
    import qrcode
    import qrcode.image.svg

    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=10, border=1)
    svg = img.to_string(encoding="unicode")
    return svg[svg.index("<svg"):]


def render(context: dict, out_dir: Path, pdf: bool = True) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=select_autoescape(["html"]))
    context = dict(context, font_css=font_css(), qr=qr_svg(context["meta"]["repo"]) if context["meta"].get("repo") else "")
    html = env.get_template("report.html.j2").render(**context)
    paths = {"html": out_dir / "report.html"}
    paths["html"].write_text(html, encoding="utf-8")
    if pdf and (printed := try_print_pdf(paths["html"], out_dir / "report.pdf")):
        paths["pdf"] = printed
    return paths


def try_print_pdf(html: Path, pdf: Path) -> Path | None:
    """Print the PDF, or say why not and how to print it by hand; the HTML report is kept either way."""
    pdf.unlink(missing_ok=True)            # a failed print must not leave an older build's PDF behind
    try:
        print_pdf(html, pdf)
        return pdf
    except (RuntimeError, OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"PDF not printed ({e}). The report is complete in {html}: open it in Chrome or Chromium "
              "and use Print > Save as PDF (A4, margins none, background graphics on).")
        return None


def print_pdf(html: Path, pdf: Path) -> None:
    chrome = CHROME if Path(CHROME).exists() else shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("Chrome/Chromium is needed to print the PDF")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=5000",
                    f"--print-to-pdf={pdf}", html.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)


def nonconformances(r: ImageResult) -> list[dict]:
    return [{"part": p.name, "outcome": p.outcome, "edge_status": p.status,
             "certainty": shown_certainty(p)[0], "distance_sigma": shown_certainty(p)[1],
             "rule": p.outcome_rule, "evidence": p.reason,
             "bbox_cad_xyxy": [int(v) for v in p.bbox] if p.bbox else None, "bbox_photo_xyxy": photo_box(p)}
            for p in r.parts if p.outcome in (C.MISSING, C.NEEDS_REVIEW)]


def ncr_example(r: ImageResult) -> str:
    """Short pretty JSON of one inspection's first non-conformance, for the report."""
    ncr = nonconformances(r)
    lines = ["{", f'  "case": {json.dumps(r.case)}, "photo": {json.dumps(r.photo)},',
             f'  "outcome_counts": {json.dumps(r.outcome_counts())},', '  "nonconformances": [{']
    if ncr:
        lines += [f'    "{k}": {json.dumps(v)},' for k, v in ncr[0].items() if k != "evidence"]
        lines[-1] = lines[-1].rstrip(",")
    lines += ["  }" + (f", … {len(ncr) - 1} more" if len(ncr) > 1 else "") + "]", "}"]
    return "\n".join(lines)


def write_json(results: list[ImageResult], path: Path, extra: dict | None = None) -> None:
    """Machine-readable result, shaped like a non-conformance log an MES/QMS could ingest."""
    doc = {"schema": "asbuilt-inspection/2", "inspections": []}
    for r in results:
        d = r.to_dict()
        d["nonconformances"] = nonconformances(r)
        doc["inspections"].append(d)
    if extra:
        doc.update(extra)
    path.write_text(json.dumps(doc, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
