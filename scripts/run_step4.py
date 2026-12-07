"""Step 4: hole-transplant experiment with editing controls (docs/STEP4_HOLE_TRANSPLANT_PROTOCOL.md).

The detector is frozen at the Step 3 "both" policy; manifest.json records SHA-256 hashes of its
files and every parameter value. Results are synthetic and reported apart from the original images.

Run 1 (outputs/step4): edits blend over whatever lies in the circle. Its sham control failed.
Run 2 (outputs/step4_run2): edits confined to the locally aligned plate footprint (protocol
amendment A1, declared before run 2 was executed). Same edit list and random draws.

    python scripts/run_step4.py --data ../data --run 1
    python scripts/run_step4.py --data ../data --run 2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbuilt import structure  # noqa: E402
from asbuilt.classification import Policy, classify, classify_large  # noqa: E402
from asbuilt.dataset import discover_cases  # noqa: E402
from asbuilt.detection import NULL_QUANTILE, Params, measure_large_parts, measure_parts  # noqa: E402
from asbuilt.evidence import RED, caption, crop_box, fastener_panel, outline, row, save_jpeg, stack  # noqa: E402
from asbuilt.transplant import EditSpec, align_surface, apply_edit, blend_weight, parent_footprint  # noqa: E402
from asbuilt.visibility import assess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ["asbuilt/dataset.py", "asbuilt/visibility.py", "asbuilt/detection.py", "asbuilt/structure.py", "asbuilt/classification.py"]
HOLES, HEADS = ["Bolts_M8_1", "Bolts_M8_2"], ["Bolts_M8_3", "Bolts_M8_4"]
EXPECT = {"H": "Missing", "P": "Present", "E": "Missing"}
SEED = 2026
GATE_SEAM = 1.5          # run 2 validity gate (b): median sham seam probe per position must not exceed this


def manifest(run: int) -> dict:
    return {
        "run": run,
        "files_sha256": {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FROZEN},
        "edit_pipeline_sha256": hashlib.sha256((ROOT / "asbuilt/transplant.py").read_bytes()).hexdigest(),
        "params": repr(Params()), "policy": repr(Policy()), "null_quantile": NULL_QUANTILE,
        "structure": {k: getattr(structure, k) for k in ("N_ANGLES", "R_RANGE", "CONSIST_TOL", "HEAD_BAND", "CORE_FRAC",
                                                         "FACE_ON_MIN_SOLIDITY", "FACE_ON_MAX_ASPECT", "FACE_ON_MIN_CIRCULARITY")},
        "seed": SEED,
    }


def outcomes_all(photo, labels, vis) -> tuple[dict, dict]:
    ms = {m.part: m for m in measure_parts(photo, labels, vis)}
    lms = {m.part: m for m in measure_large_parts(photo, labels, vis)}
    out = {}
    for v in vis:
        if not v.inspectable:
            continue
        out[v.name] = (classify_large(v, lms[v.name]) if v.name in lms else classify(v, ms.get(v.name))).outcome
    return out, ms


def bare_spots(labels, vis, plate_value, r_eq, rng, n) -> list[tuple[float, float]]:
    plate = (labels == plate_value).astype(np.uint8)
    inside = cv2.distanceTransform(plate, cv2.DIST_L2, 5) >= 1.85 * r_eq
    far = np.ones(labels.shape, np.uint8)          # 0 on every fastener-sized part
    for v in vis:
        if v.inspectable and v.value != plate_value and v.largest_solid_px < 0.2 * plate.sum():
            far[v.full_mask(labels.shape)] = 0
    away = cv2.distanceTransform(far, cv2.DIST_L2, 5) >= 2.6 * r_eq
    ys, xs = np.nonzero(inside & away)
    keep = (ys % 20 == 0) & (xs % 20 == 0)
    pts = list(zip(xs[keep].astype(float), ys[keep].astype(float)))
    idx = rng.choice(len(pts), size=min(n, len(pts)), replace=False)
    return [pts[i] for i in idx]


def probe(edited, w, centre, radius, feather, r_eq) -> float:
    """Gradient in the blend rim relative to bare surface just outside it (> 1: the rim is visible as an edge)."""
    g = cv2.GaussianBlur(cv2.cvtColor(edited, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    band = (w > 0.25) & (w < 0.75)
    yy, xx = np.ogrid[:w.shape[0], :w.shape[1]]
    d = np.hypot(xx - centre[0], yy - centre[1])
    outside = (w == 0) & (d >= radius + feather) & (d <= radius + feather + 0.5 * r_eq)
    return float(grad[band].mean() / max(float(grad[outside].mean()), 1e-3)) if band.any() and outside.any() else float("nan")


def seam(photo, edited, w) -> float:
    """Gradient in the blend rim of the edited photo / the same band of the original (1 = no added edge)."""
    band = (w > 0.25) & (w < 0.75)
    if not band.any():
        return float("nan")

    def grad(img):
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return float(grad(edited)[band].mean() / max(float(grad(photo)[band].mean()), 1e-3))


def before_after(photo, edited, w, centre, r_eq) -> np.ndarray:
    half = int(2.2 * r_eq)
    x0, y0, x1, y1 = crop_box((int(centre[0]), int(centre[1]), int(centre[0]) + 1, int(centre[1]) + 1), half, photo.shape)
    rim = (w[y0:y1, x0:x1] >= 0.5)
    return row([photo[y0:y1, x0:x1], outline(edited[y0:y1, x0:x1], rim, RED, 1)], height=200)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--run", type=int, choices=(1, 2), default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or ("outputs/step4" if args.run == 1 else "outputs/step4_run2"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest(args.run), indent=1))

    (case,) = discover_cases(Path(args.data) / "TestCase2")
    labels = case.load_mask()
    vis = assess(labels, case.parts)
    vbn = {v.name: v for v in vis}
    cad = case.load_cad()
    photo = case.load_real(case.real_paths[0], (labels.shape[1], labels.shape[0]))

    baseline, base_ms = outcomes_all(photo, labels, vis)
    step3 = {r["part"]: r["outcome"] for r in json.loads((ROOT / "outputs/step3/results.json").read_text())
             if r["case"] == "TestCase2" and r["visibility"] == "inspectable"}
    assert baseline == step3, f"baseline differs from Step 3: {baseline} vs {step3}"

    centre, r_eq = {}, {}
    for p in HOLES + HEADS:
        m = base_ms[p]
        s = m.structure
        centre[p] = (m.window[0] + m.centre[0] + s["ring_dx"], m.window[1] + m.centre[1] + s["ring_dy"])
        r_eq[p] = s["r_eq"]
    r_bar = float(np.mean(list(r_eq.values())))
    rng = np.random.default_rng(SEED)
    spots = bare_spots(labels, vis, vbn["Side cover-1"].value, r_bar, rng, 48)
    footprint = parent_footprint(labels, vbn["Side cover-1"].value) if args.run == 2 else None
    surf_cache = {}

    def surface_at(c, r):
        key = (round(c[0], 1), round(c[1], 1), round(r, 2))
        if key not in surf_cache:
            surf_cache[key] = align_surface(photo, footprint, c, int(np.ceil(1.8 * r)) + 4)
        return surf_cache[key]

    def draw(kind, donor, target, donor_part, target_part, rot_k, size_r):
        return {"kind": kind, "donor_part": donor_part, "target_part": target_part,
                "spec": EditSpec(kind=kind, donor=donor, target=target, r_eq=size_r, rot_k=rot_k,
                                 grow=0.10 + float(rng.uniform(0.10, 0.30)),   # hex circumradius 1.10 r_eq + 10-30% r_eq
                                 feather=float(rng.uniform(2, 8)), shift=tuple(rng.uniform(-3, 3, 2).round(2)),
                                 jpeg_q=int(rng.integers(85, 96)), noise=True, seed=int(rng.integers(1 << 30)))}

    edits = []
    for _ in range(2):
        for k in range(4):
            for d in HOLES:
                for t in HEADS:
                    edits.append(draw("H", centre[d], centre[t], d, t, k, r_eq[t]))
            for d in HEADS:
                for t in HOLES:
                    edits.append(draw("P", centre[d], centre[t], d, t, k, r_eq[t]))
            for p in HOLES + HEADS:
                edits.append(draw("S", centre[p], centre[p], p, p, k, r_eq[p]))
            for t in HEADS:
                edits.append(draw("E", spots.pop(), centre[t], "bare plate", t, k, r_eq[t]))
    for i in range(16):
        edits.append(draw("B", spots.pop(), spots.pop(), "bare plate", "bare plate", i % 4, r_bar))
    for q in (85, 90, 95):
        edits.append({"kind": "J", "donor_part": "-", "target_part": "-",
                      "spec": EditSpec(kind="J", donor=(0, 0), target=(0, 0), r_eq=r_bar, jpeg_q=q, noise=False)})

    rows, sheets = [], defaultdict(list)
    for i, e in enumerate(edits):
        spec: EditSpec = e["spec"]
        r = {"id": i, "run": args.run, "kind": e["kind"], "donor": e["donor_part"], "target": e["target_part"],
             "rot_deg": 90 * spec.rot_k, "blend_radius_req": round(1 + spec.grow, 3), "feather_px": round(spec.feather, 2),
             "shift_px": list(spec.shift), "jpeg_q": spec.jpeg_q, "seed": spec.seed}
        if footprint is not None and e["kind"] != "J":
            st, r["surface_shift_target"] = surface_at(spec.target, spec.r_eq)
            sd, r["surface_shift_donor"] = surface_at(spec.donor, spec.r_eq)
            edited, w = apply_edit(photo, spec, target_surface=st, donor_surface=sd)
            half = int(np.ceil(1.8 * spec.r_eq)) + 4
            full = blend_weight(2 * half + 1, half, half, spec.r_eq * (1 + spec.grow), spec.feather).sum()
            r["blend_kept"] = round(float(w.sum() / full), 3)
        else:
            edited, w = apply_edit(photo, spec)
        if e["kind"] != "J":
            r["seam"] = round(seam(photo, edited, w), 3)
        if e["kind"] in ("H", "P", "S", "E"):
            v = vbn[e["target_part"]]
            (m,) = measure_parts(edited, labels, vis, names=[v.name])
            d = classify(v, m)
            want = baseline[v.name] if e["kind"] == "S" else EXPECT[e["kind"]]
            if e["kind"] == "S":
                verdict = "unchanged" if d.outcome == want else "changed"
            else:
                verdict = "correct" if d.outcome == want else ("safe" if d.outcome == "Needs Review" else "wrong")
            r.update(outcome=d.outcome, expected=want, verdict=verdict, rule=d.rule, ring_state=d.ring_state,
                     core_state=d.core_state, reason=d.reason,
                     edge_ring_pos=round(m.structure.get("edge_ring_pos", float("nan")), 3),
                     margin_ring_consistency=round(m.margin.get("edge_ring_consistency", float("nan")), 2),
                     margin_core=round(m.margin.get("core_ratio", float("nan")), 2),
                     margin_grad=round(m.margin["grad_ratio"], 2), margin_spread=round(m.margin["spread_ratio"], 2),
                     probe=round(probe(edited, w, spec.target, spec.r_eq * (1 + spec.grow), spec.feather, spec.r_eq), 3))
            panel = stack([caption(before_after(photo, edited, w, spec.target, spec.r_eq),
                                       [f"edit {i} [{e['kind']}] {e['donor_part']} -> {e['target_part']}, rotated {90 * spec.rot_k} deg, "
                                        f"blend radius {1 + spec.grow:.2f} x r_eq, feather {spec.feather:.1f}px, shift {spec.shift}, "
                                        f"JPEG q{spec.jpeg_q}, seed {spec.seed}  |  left: original, right: edited (red = blend rim)",
                                        f"expected {want}, got {d.outcome} -> {verdict}"]),
                               fastener_panel(edited, cad, labels, m, v, d)])
            save_jpeg(out / "evidence" / e["kind"] / f"{i:03d}_{e['donor_part']}_to_{e['target_part']}_r{90 * spec.rot_k}.jpg".replace(" ", "_"),
                      panel, 80)
            if len(sheets[e["kind"]]) < 8:
                sheets[e["kind"]].append(panel)
        else:
            outs, _ = outcomes_all(edited, labels, vis)
            changed = {p: (baseline[p], o) for p, o in outs.items() if o != baseline[p]}
            r.update(outcome="; ".join(f"{p}: {a}->{b}" for p, (a, b) in changed.items()) or "no change",
                     expected="no change", verdict="unchanged" if not changed else "changed")
            if e["kind"] == "B":
                r["probe"] = round(probe(edited, w, spec.target, spec.r_eq * (1 + spec.grow), spec.feather, spec.r_eq), 3)
                panel = caption(before_after(photo, edited, w, spec.target, spec.r_eq),
                                [f"edit {i} [B] bare plate -> bare plate at ({spec.target[0]:.0f}, {spec.target[1]:.0f}); {r['outcome']}"])
                save_jpeg(out / "evidence" / "B" / f"{i:03d}.jpg", panel, 80)
        rows.append(r)
        print(f"{i:3d} {e['kind']} {e['donor_part']:>11s} -> {e['target_part']:<11s} {r['outcome'][:60]:60s} {r['verdict']}")

    for k, ps in sheets.items():
        save_jpeg(out / f"sheet_{k}.jpg", stack(ps), 75)
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    with open(out / "results.csv", "w", newline="") as f:
        cols = sorted({c for r in rows for c in r}, key=lambda c: (c not in rows[0], c))
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    write_summary(out, rows, baseline, args.run)
    print((out / "evaluation.md").read_text())


def gate(rows: list[dict]) -> tuple[bool, list[str]]:
    """Run 2 validity gate (protocol amendment A1): (a) no sham changed, (b) median sham seam <= GATE_SEAM per position."""
    L = ["| Position | Shams | Changed | Median seam probe | Max seam probe |", "|---|---|---|---|---|"]
    ok = True
    for p in HOLES + HEADS:
        rs = [r for r in rows if r["kind"] == "S" and r["target"] == p]
        ch = sum(r["verdict"] == "changed" for r in rs)
        med, mx = float(np.median([r["seam"] for r in rs])), float(np.max([r["seam"] for r in rs]))
        ok &= ch == 0 and med <= GATE_SEAM
        L.append(f"| {p} | {len(rs)} | {ch} | {med:.2f} | {mx:.2f} |")
    return ok, L


def write_summary(out: Path, rows: list[dict], baseline: dict, run: int) -> None:
    ok, gate_rows = gate(rows)
    verdict = ("PASSED: H/P/E results below are reported as reliable (within the limits stated)." if ok else
               "FAILED: by the pre-registered rule, the H/P/E results below are reported as unreliable.")
    L = [f"# Step 4 run {run}: synthetic edits (TestCase2 donors only): optimistic upper bound", "",
         f"Run {run}: " + ("edits blend over everything inside the circle." if run == 1 else
                           "edits confined to the locally aligned plate footprint (protocol amendment A1)."), "",
         f"## Validity gate: {verdict}", "",
         f"(a) no sham edit changes outcome; (b) median seam probe of the shams at each position <= {GATE_SEAM}. "
         "Seam probe = gradient in the blend rim, edited / original (1 = no added edge).", ""] + gate_rows + ["",
         "Detector frozen at the Step 3 'both' policy (hashes in manifest.json). Counts only. These edits come from "
         "2 holes and 2 heads in one photo, so they are not independent samples, and they reuse the two holes the "
         "shape checks were designed on: they test robustness to position, rotation and blending, not new hole appearances.", "",
         "## Outcomes by edit type", "",
         "| Type | What | Edits | Present | Missing | Needs Review | Expected | Wrong | Changed (controls) |",
         "|---|---|---|---|---|---|---|---|---|"]
    what = {"H": "hole -> head position", "P": "head -> hole position", "S": "sham (own patch, same pipeline)",
            "E": "bare plate -> head (erase)", "B": "bare plate -> bare plate", "J": "JPEG re-encode only"}
    for k in "HPSEBJ":
        rs = [r for r in rows if r["kind"] == k]
        if not rs:
            continue
        c = Counter(r["outcome"] for r in rs) if k in "HPSE" else Counter()
        exp = {"S": "own Step 3 outcome", "B": "no part changes", "J": "no part changes"}.get(k, EXPECT.get(k, ""))
        wrong = sum(r["verdict"] == "wrong" for r in rs)
        changed = sum(r["verdict"] == "changed" for r in rs)
        L.append(f"| {k} | {what[k]} | {len(rs)} | {c.get('Present', '-') if k in 'HPSE' else '-'} | "
                 f"{c.get('Missing', '-') if k in 'HPSE' else '-'} | {c.get('Needs Review', '-') if k in 'HPSE' else '-'} | "
                 f"{exp} | {wrong if k in 'HPE' else '-'} | {changed if k in 'SBJ' else '-'} |")
    L += ["", "## By target (H, P, E) and by part (S)", "", "| Type | Donor -> target | Present | Missing | Needs Review |", "|---|---|---|---|---|"]
    groups = defaultdict(Counter)
    for r in rows:
        if r["kind"] in "HPSE":
            groups[(r["kind"], f"{r['donor']} -> {r['target']}")][r["outcome"]] += 1
    for (k, pair), c in sorted(groups.items()):
        L.append(f"| {k} | {pair} | {c.get('Present', 0)} | {c.get('Missing', 0)} | {c.get('Needs Review', 0)} |")
    L += ["", "Sham baseline (Step 3 outcomes): " + ", ".join(f"{p} {baseline[p]}" for p in HOLES + HEADS), "",
          "## Which shape check moved (H and P)", "", "| Type | Ring state | Core state | Edits |", "|---|---|---|---|"]
    sc = Counter((r["kind"], r["ring_state"], r["core_state"]) for r in rows if r["kind"] in "HP")
    for (k, rs, cs), n in sorted(sc.items()):
        L.append(f"| {k} | {rs} | {cs} | {n} |")
    L += ["", "## Probes by type and verdict", "",
          "Seam = rim gradient edited / original. Run-1 probe = rim gradient / bare surface just outside the circle.", "",
          "| Type | Verdict | Edits | Median seam | Median run-1 probe |", "|---|---|---|---|---|"]
    pc = defaultdict(lambda: ([], []))
    for r in rows:
        if r.get("seam") is not None:
            pc[(r["kind"], r["verdict"])][0].append(r["seam"])
            if r.get("probe") is not None and not np.isnan(r["probe"]):
                pc[(r["kind"], r["verdict"])][1].append(r["probe"])
    for (k, vd), (ss, ps) in sorted(pc.items()):
        L.append(f"| {k} | {vd} | {len(ss)} | {np.nanmedian(ss):.2f} | {np.median(ps) if ps else float('nan'):.2f} |")
    ctrl = [r for r in rows if r["kind"] in "BJ" and r["verdict"] == "changed"]
    L += ["", "## Control edits that changed an outcome", ""] + ([f"- edit {r['id']} [{r['kind']}]: {r['outcome']}" for r in ctrl] or ["- none"])
    (out / "evaluation.md").write_text("\n".join(L) + "\n")
    (out / "evaluation.json").write_text(json.dumps({"rows": len(rows), "groups": {f"{k}|{p}": dict(c) for (k, p), c in groups.items()}}, indent=1))


if __name__ == "__main__":
    main()
