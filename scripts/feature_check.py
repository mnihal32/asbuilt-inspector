"""Step 2 feature check: do the classical features separate present from missing parts on the real images?

No decisions are made here. For every measured part in every photo it records the
features, their z-scores against the bare-surface null, the peer comparison and the
ground-truth row, then summarises how well each feature separates the labelled
classes. The detector never sees BG_00.png when judging a TestImage.

    python scripts/feature_check.py --data ../data --out outputs/step2
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbuilt.dataset import discover_cases  # noqa: E402
from asbuilt.detection import FEATURES, Params, measure_parts  # noqa: E402
from asbuilt.evidence import (CYAN, GREEN, MAGENTA, YELLOW, caption, crop_box, outline, row,  # noqa: E402
                              save_jpeg, stack)
from asbuilt.visibility import assess  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def part_type(name: str) -> str:
    return re.sub(r"[\s_.-]*\d+(\.\d+)?$", "", name)


def evidence_panel(photo, cad, labels, m, vis_by_name, gt) -> np.ndarray:
    v = vis_by_name[m.part]
    x0, y0, x1, y1 = crop_box(v.bbox, max(30, v.size // 2), labels.shape)
    wx0, wy0 = m.window[:2]
    sl = (slice(y0 - wy0, y1 - wy0), slice(x0 - wx0, x1 - wx0))
    region = v.full_mask(labels.shape)[y0:y1, x0:x1]
    roi, ring = m.roi[sl], m.ring[sl]
    ph = photo[y0:y1, x0:x1]

    t1 = ph.copy()
    t1[ring] = (0.55 * t1[ring] + 0.45 * np.array(MAGENTA)).astype(np.uint8)
    t1 = outline(outline(t1, region, GREEN, 2), roi, YELLOW, 2)

    g = cv2.GaussianBlur(cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    t2 = outline(cv2.cvtColor(np.clip(grad * 255 / max(np.percentile(grad, 99.5), 1), 0, 255).astype(np.uint8),
                              cv2.COLOR_GRAY2BGR), roi, YELLOW, 1)

    p1, p99 = np.percentile(g[ring], [1, 99]) if ring.any() else (0, 255)
    t3 = (0.35 * ph).astype(np.uint8)
    t3[(g > p99) & roi] = (60, 60, 255)
    t3[(g < p1) & roi] = (255, 140, 40)
    t3 = outline(t3, roi, YELLOW, 1)

    t4 = outline(cad[y0:y1, x0:x1], region, GREEN, 2)

    # context: the null spots on a wider view
    cx0, cy0, cx1, cy1 = m.window
    ctx = photo[cy0:cy1, cx0:cx1].copy()
    for bx0, by0, bx1, by1 in m.null_boxes:
        cv2.rectangle(ctx, (bx0 - cx0, by0 - cy0), (bx1 - cx0, by1 - cy0), CYAN, max(2, v.size // 40))
    ctx = outline(ctx, m.roi, YELLOW, max(2, v.size // 30))

    r = row([t1, t2, t3, t4, ctx], height=190)
    zs = "  ".join(f"{k}={m.features[k]:.2f} (z {m.z[k]:+.1f})" for k in FEATURES)
    label = gt.get("label") if gt else None
    return caption(r, [
        f"{m.part}  |  ground truth: {label} [{gt.get('certainty') if gt else '-'}]  |  parent: {m.parent}  tol {m.tol_px}px  "
        f"null spots {m.n_null}  silhouette share {m.bg_share:.2f}  crop x{x0}-{x1} y{y0}-{y1}",
        zs,
        "tiles: photo (green=mask part, yellow=search region, magenta=reference ring) | gradient | "
        "red=brighter / blue=darker than ring | CAD | null spots (cyan)",
    ], scale=0.42)


def run(data: Path, params: Params, gt_rows: dict, out: Path | None) -> list[dict]:
    rows = []
    for case_dir in sorted(p for p in data.iterdir() if p.is_dir()):
        (case,) = discover_cases(case_dir)
        labels = case.load_mask()
        vis = assess(labels, case.parts)
        vis_by_name = {v.name: v for v in vis}
        cad = case.load_cad() if out else None
        for photo_path in case.real_paths:
            photo = case.load_real(photo_path, (labels.shape[1], labels.shape[0]))
            ms = measure_parts(photo, labels, vis, params)
            panels = []
            for m in ms:
                gt = gt_rows.get((case_dir.name, photo_path.name, m.part), {})
                r = {"case": case_dir.name, "photo": photo_path.name, "part": m.part, "type": part_type(m.part),
                     "label": gt.get("label"), "certainty": gt.get("certainty"), "scored_in": gt.get("scored_in"),
                     "parent": m.parent, "tol_px": m.tol_px, "roi_px": m.roi_px, "ring_px": m.ring_px,
                     "n_null": m.n_null, "bg_share": round(m.bg_share, 3), "note": m.note}
                for k in FEATURES:
                    r[k] = m.features[k]
                    r["z_" + k] = m.z[k]
                rows.append(r)
                if out:
                    panels.append(evidence_panel(photo, cad, labels, m, vis_by_name, gt))
            if out and panels:
                save_jpeg(out / "evidence" / f"{case_dir.name}_{photo_path.stem}.jpg", stack(panels), 82)
    # peer comparison: z minus the median z of same-type parts in the same photo (self excluded)
    for r in rows:
        peers = [p for p in rows if p["case"] == r["case"] and p["photo"] == r["photo"]
                 and p["type"] == r["type"] and p["part"] != r["part"]]
        for k in FEATURES:
            r["peer_dz_" + k] = (r["z_" + k] - float(np.median([p["z_" + k] for p in peers]))) if peers else float("nan")
        r["n_peers"] = len(peers)
    return rows


def separation(rows: list[dict], key: str) -> dict:
    pres = [r[key] for r in rows if r["scored_in"] == "primary" and r["label"] == "present"]
    miss = [r[key] for r in rows if r["scored_in"] == "primary" and r["label"] == "missing"]
    return {"n_present": len(pres), "n_missing": len(miss),
            "min_present": min(pres), "max_missing": max(miss), "gap": min(pres) - max(miss)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="outputs/step2")
    args = ap.parse_args()
    out = Path(args.out)
    gt = json.loads((ROOT / "ground_truth/gt.json").read_text())
    gt_rows = {(r["case"], r["photo"], r["part"]): r for r in gt["rows"]}

    t = time.time()
    rows = run(Path(args.data), Params(), gt_rows, out)
    print(f"measured {len(rows)} part-photo pairs in {time.time() - t:.0f}s")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "features.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sens = {}
    for tf in (0.08, 0.15, 0.25):
        rs = rows if tf == 0.15 else run(Path(args.data), Params(tol_frac=tf), gt_rows, None)
        sens[tf] = {k: separation(rs, "z_" + k)["gap"] for k in FEATURES}

    vis_sens = {}
    for case_dir in sorted(p for p in Path(args.data).iterdir() if p.is_dir()):
        (case,) = discover_cases(case_dir)
        lab = case.load_mask()
        vis_sens[case_dir.name] = {a: sum(v.inspectable for v in assess(lab, case.parts, min_solid_px=a))
                                   for a in (1, 100, 400, 1000, 2700, 2800, 5000)}

    summary = {"separation_z": {k: separation(rows, "z_" + k) for k in FEATURES},
               "separation_peer_dz": {k: separation([r for r in rows if r["n_peers"]], "peer_dz_" + k) for k in FEATURES},
               "tolerance_sensitivity_gap": sens, "visibility_threshold_sensitivity": vis_sens}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
