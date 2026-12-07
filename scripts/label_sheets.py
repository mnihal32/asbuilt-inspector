"""Make labelling sheets: one row per inspectable part with CAD crop, photo crop and outline.

These are what the human labeller looks at when writing ground_truth/visual_labels.json.

    python scripts/label_sheets.py --data ../data --out outputs/labelling
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asbuilt.dataset import discover_cases  # noqa: E402
from asbuilt.evidence import GREEN, caption, crop_box, outline, row, save_jpeg, stack  # noqa: E402
from asbuilt.visibility import assess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="outputs/labelling")
    args = ap.parse_args()

    for case_dir in sorted(Path(args.data).iterdir()):
        if not case_dir.is_dir():
            continue
        (case,) = discover_cases(case_dir)
        labels = case.load_mask()
        cad = case.load_cad()
        vis = [v for v in assess(labels, case.parts) if v.inspectable and v.size < 0.5 * max(labels.shape)]
        photos = {p.name: case.load_real(p, (labels.shape[1], labels.shape[0])) for p in case.real_paths}
        for pname, photo in photos.items():
            rows = []
            for v in vis:
                x0, y0, x1, y1 = crop_box(v.bbox, max(20, v.size // 3), labels.shape)
                m = v.full_mask(labels.shape)[y0:y1, x0:x1]
                tiles = [outline(cad[y0:y1, x0:x1], m, GREEN), photo[y0:y1, x0:x1], outline(photo[y0:y1, x0:x1], m, GREEN)]
                r = row(tiles, height=180)
                rows.append(caption(r, [f"v{v.value} {v.name}  crop x{x0}-{x1} y{y0}-{y1}  solid {v.largest_solid_px}px"]))
            save_jpeg(Path(args.out) / f"{case_dir.name}_{Path(pname).stem}.jpg", stack(rows), 80)
            print("wrote", case_dir.name, pname, len(rows), "parts")


if __name__ == "__main__":
    main()
