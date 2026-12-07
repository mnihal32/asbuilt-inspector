"""Build the inspection report: HTML (interactive) + PDF (for submission) + JSON."""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .pipeline import MISSING, NOT_VISIBLE, PRESENT, SUSPECT, UNCONFIRMED, ImageResult, Inspector
from .visualize import evidence_pair, jpeg_uri, label_anchor, object_view, part_path

HERE = Path(__file__).parent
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


def verdict(res: ImageResult) -> tuple[str, str]:
    """Headline over the parts the photo can settle; unconfirmed ones are named apart."""
    c = res.counts()
    n = c[PRESENT] + c[MISSING] + c[SUSPECT]
    bad = c[MISSING] + c[SUSPECT]
    tail = f", {c[UNCONFIRMED]} unconfirmed" if c[UNCONFIRMED] else ""
    if bad == 0:
        return "ok", f"All {n} checked parts present{tail}"
    if c[MISSING] and c[SUSPECT]:
        return "bad", f"{c[MISSING]} missing and {c[SUSPECT]} suspect, of {n} checked parts{tail}"
    kind = "missing" if c[MISSING] else "suspect"
    return "bad", f"{bad} of {n} checked parts {kind}{tail}"


def brief(p) -> str:
    """One-line evidence for compact tables (the full sentence stays in p.reason)."""
    if p.status == MISSING:
        return f"No matching outline (edge match {p.edge_score:.2f}, coverage {p.edge_coverage:.0%})"
    if p.status == SUSPECT:
        return f"Outline found, but looks {p.appearance_rel:.0%} like its identical parts"
    return p.reason


def photo_block(insp: Inspector, res: ImageResult, real: np.ndarray, width: int, evidence: bool = True) -> dict:
    view = object_view(insp.labels, width)
    rows = []
    for p in res.parts:
        if p.status == NOT_VISIBLE:
            continue
        t = insp.templates[p.name]
        shift = tuple(p.shift or (0, 0))
        row = {
            "name": p.name, "short": short_name(p.name), "status": p.status,
            "conf": round(p.confidence * 100), "reason": p.reason, "brief": brief(p),
            "edge": p.edge_score, "cov": p.edge_coverage, "app": p.appearance,
            "where": where(t, view),
            "path_real": part_path(t, view, shift), "path_cad": part_path(t, view),
            "anchor_real": label_anchor(t, view, shift), "anchor_cad": label_anchor(t, view),
        }
        if evidence and p.status in (MISSING, SUSPECT):
            row["ev_cad"], row["ev_real"] = evidence_pair(insp.cad, real, t, shift)
        rows.append(row)
    order = {MISSING: 0, SUSPECT: 1, UNCONFIRMED: 2, PRESENT: 3}
    rows.sort(key=lambda r: (order[r["status"]], r["short"]))
    tone, headline = verdict(res)
    flagged = [r for r in rows if r["status"] in (MISSING, SUSPECT)]
    by_status = [(s, [r["short"] for r in flagged if r["status"] == s]) for s in (MISSING, SUSPECT)]
    return {
        "flag_lines": [(s, names) for s, names in by_status if names],
        "label": res.label, "photo": res.photo, "img": jpeg_uri(real, view), "w": view.width, "h": view.height,
        "rows": rows, "flagged": flagged, "counts": res.counts(), "tone": tone, "headline": headline,
        "hidden": [short_name(p.name) for p in res.parts if p.status == NOT_VISIBLE],
        "unconfirmed": [short_name(p.name) for p in res.parts if p.status == UNCONFIRMED],
        "seconds": res.seconds, "alignment": res.alignment,
    }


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
    if pdf:
        paths["pdf"] = out_dir / "report.pdf"
        print_pdf(paths["html"], paths["pdf"])
    return paths


def print_pdf(html: Path, pdf: Path) -> None:
    chrome = CHROME if Path(CHROME).exists() else shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        raise RuntimeError("Chrome/Chromium is needed to print the PDF")
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=5000",
                    f"--print-to-pdf={pdf}", html.resolve().as_uri()],
                   check=True, capture_output=True, timeout=180)


def nonconformances(r: ImageResult) -> list[dict]:
    return [{"part": p.name, "type": "missing" if p.status == MISSING else "suspect",
             "confidence": round(p.confidence, 2), "evidence": p.reason,
             "bbox_xyxy": [int(v) for v in p.bbox] if p.bbox else None}
            for p in r.parts if p.status in (MISSING, SUSPECT)]


def ncr_example(r: ImageResult) -> str:
    """Short pretty JSON of one inspection's first non-conformance, for the report."""
    ncr = nonconformances(r)
    lines = ["{", f'  "case": {json.dumps(r.case)}, "photo": {json.dumps(r.photo)},',
             f'  "counts": {json.dumps(r.counts())},', '  "nonconformances": [{']
    if ncr:
        lines += [f'    "{k}": {json.dumps(v)},' for k, v in ncr[0].items()]
        lines[-1] = lines[-1].rstrip(",")
    lines += ["  }" + (f", … {len(ncr) - 1} more" if len(ncr) > 1 else "") + "]", "}"]
    return "\n".join(lines)


def write_json(results: list[ImageResult], path: Path, extra: dict | None = None) -> None:
    """Machine-readable result, shaped like a non-conformance log an MES/QMS could ingest."""
    doc = {"schema": "asbuilt-inspection/1", "inspections": []}
    for r in results:
        d = r.to_dict()
        d["nonconformances"] = nonconformances(r)
        doc["inspections"].append(d)
    if extra:
        doc.update(extra)
    path.write_text(json.dumps(doc, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
