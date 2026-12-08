"""Measure how much each edge-pipeline score wobbles when the part itself does not change (D3a).

Two sources of samples, deviations from the untouched photo's score for the same part:
  copies  TestCase1's three TestImages are edited copies of BG_00.png. Parts whose search area
          (bbox + local search + edge radius) contains any changed pixel are left out, so only
          parts the edit does not touch count. This includes the alignment wobble.
  nudges  each case's BG_00.png shifted by 2 px (x, then y), blurred (Gaussian 1 px), and
          re-encoded as JPEG at quality 85 and 95.
sigma = root mean square of the deviations per score and source; the noisier source sets each
score's sigma (the copies, which carry the alignment wobble, are 2-5x noisier than the nudges).
The copies give only 33 samples per score from 11 parts, so sigma is provisional. BG_00.png is used here only to measure
noise, never when judging a photo. Writes asbuilt/noise_sigma.json.

    python scripts/measure_noise.py --data ../data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asbuilt.dataset import discover_cases  # noqa: E402
from asbuilt.pipeline import Inspector  # noqa: E402

SCORES = ("edge_score", "edge_coverage", "erased_score", "erased_coverage")
OUT = Path(__file__).resolve().parents[1] / "asbuilt" / "noise_sigma.json"


def nudges(img: np.ndarray) -> dict[str, np.ndarray]:
    h, w = img.shape[:2]
    def shift(dx, dy):
        return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)
    def jpeg(q):
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return {"shift x 2px": shift(2, 0), "shift y 2px": shift(0, 2),
            "blur 1px": cv2.GaussianBlur(img, (0, 0), 1.0), "jpeg q85": jpeg(85), "jpeg q95": jpeg(95)}


def deviations(base, other, keep) -> list[tuple[str, str, float]]:
    b = {p.name: p for p in base.parts}
    out = []
    for p in other.parts:
        q = b.get(p.name)
        if q is None or not keep(p.name):
            continue
        for s in SCORES:
            x, y = getattr(p, s), getattr(q, s)
            if x is not None and y is not None:
                out.append((p.name, s, float(x) - float(y)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    args = ap.parse_args()
    samples = []                                  # (source, case, photo/nudge, part, score, deviation)
    for case_dir in sorted(p for p in Path(args.data).iterdir() if p.is_dir()):
        (case,) = discover_cases(case_dir)
        ins = Inspector(case, use_deep=False)
        orig_path = next(p for p in case.real_paths if p.name == "BG_00.png")
        orig = case.load_real(orig_path, (ins.w, ins.h))
        base = ins.inspect(orig_path, image=orig)
        reach = ins.params["local"] + ins.params["radius"] + 2
        for p in case.real_paths:
            if p == orig_path:
                continue
            img = case.load_real(p, (ins.w, ins.h))
            changed = np.abs(img.astype(int) - orig.astype(int)).max(axis=2) > 0

            def untouched(name, changed=changed):
                t = ins.templates.get(name)
                if t is None:                     # not in this view: no scores to compare
                    return False
                x0, y0, x1, y1 = t.bbox
                return not changed[max(y0 - reach, 0):y1 + reach, max(x0 - reach, 0):x1 + reach].any()
            r = ins.inspect(p, image=img)
            samples += [("copies", case.name, p.name, n, s, d) for n, s, d in deviations(base, r, untouched)]
        for label, img in nudges(orig).items():
            r = ins.inspect(orig_path, image=img)
            samples += [("nudges", case.name, label, n, s, d) for n, s, d in deviations(base, r, lambda n: True)]
        print(f"{case.name}: {len(samples)} samples so far")

    report = {"sigma": {}, "pooled_rms": {}, "by_source": {}, "n_samples": len(samples),
              "method": "per score: the larger RMS deviation of unchanged parts over the two sources "
                        "(copies, nudges); see scripts/measure_noise.py"}
    for s in SCORES:
        d = np.array([x[5] for x in samples if x[4] == s])
        report["pooled_rms"][s] = round(float(np.sqrt(np.mean(d ** 2))), 4)
        report["sigma"][s] = round(max(float(np.sqrt(np.mean(np.square([x[5] for x in samples if x[4] == s and x[0] == src]))))
                                       for src in ("copies", "nudges")), 4)
        for src in ("copies", "nudges"):
            ds = np.abs([x[5] for x in samples if x[4] == s and x[0] == src])
            report["by_source"][f"{s}|{src}"] = {"n": int(ds.size), "rms": round(float(np.sqrt(np.mean(ds ** 2))), 4),
                                                 "p90_abs": round(float(np.percentile(ds, 90)), 4), "max_abs": round(float(ds.max()), 4)}
    worst = sorted(samples, key=lambda x: -abs(x[5]))[:8]
    report["largest"] = [{"source": a, "case": b, "where": c, "part": n, "score": s, "deviation": round(d, 4)}
                         for a, b, c, n, s, d in worst]
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("sigma", "pooled_rms", "n_samples")}, indent=1))
    for w in report["largest"]:
        print(w)


if __name__ == "__main__":
    main()
