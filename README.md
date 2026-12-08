# As-Built Inspector

**Is every part of the CAD design actually on the real assembly?** Give it a photo of the built
assembly, the CAD render, the part mask and the part list. For every part in the list, it says
whether the part is there, with the evidence, and outlines the result on both the photo and the CAD image.

![python](https://img.shields.io/badge/python-3.11%2B-3776AB) ![tests](https://img.shields.io/badge/tests-110%20passing-2E7D32) ![gpu](https://img.shields.io/badge/GPU-not%20needed-555)

Built for the VizExperts AI Developer Intern assignment:
**PS1** (working code that marks each part present or absent) and **PS2** (an architecture for
checking position and size, with a working proof of concept).

---

## What it reports

Every part in the JSON gets exactly one of four outcomes. None is skipped.

| Outcome | Meaning |
|---|---|
| ✅ **Present** | The photo's edges follow the part's CAD outline, and the outline disappears when the part is erased. |
| ❌ **Missing** | No matching outline where the CAD expects the part. |
| ⚠️ **Needs Review** | The evidence can't settle it, so a person should look. Example: a thin bolt seen edge-on, whose outline also matches the box edge. |
| 👁️ **Not Inspectable** | The part is hidden from this camera angle. It is not counted as missing. |

Each call also carries a **certainty word** taken from measured noise, not a made-up percentage:

| Word | Distance from flipping the call | Effect |
|---|---|---|
| clear | 2σ or more | call stands |
| borderline | 1σ to 2σ | call stands, marked borderline |
| review | under 1σ | sent to **Needs Review** |

σ is how much each score moves when nothing about the part changes: near-identical copies of one
photo, 2 px shifts, blur and JPEG re-encoding (`scripts/measure_noise.py`).

## Results on the assignment data

> **Development set.** Every threshold and σ were set on these same 5 photos, and there is no held-out
> photo. These counts describe these photos, not future ones.

| Check | Result |
|---|---|
| Answer key: 5 photos, 57 clear-cut labels | **51/57** matched · **4/4** missing parts found · **0** wrong calls · **6** sent to review |
| Judgement calls (3, scored apart) | **3/3** matched |
| Stress test: erase each visible part from the real photos | **13/17** called missing · **3** sent to review · **1** missed · **0** other parts flagged |
| PS2: paste a bolt head at known offsets | error **4–6 px** (2.4–3.6% of the part's size) |
| Speed | about 2–9 s per photo on a laptop CPU |

- **All 6 review calls are the same kind of part**: thin side fasteners seen edge-on along the box
  silhouette. Their outline still matches the box edge with the part erased, so one view can't confirm them.
- **The one stress-test miss** (`Hex head .028`) is an edge-on fastener: erased, its outline locks onto
  a neighbouring structure.
- **The answer key** ([`ground_truth/gt.json`](ground_truth/gt.json)) is a provisional visual judgement,
  documented in [`GT_REVIEW.md`](ground_truth/GT_REVIEW.md). Clear-cut labels are scored, judgement calls
  are scored apart, and one uncertain part is never scored.

## Quick start

```bash
git clone https://github.com/mnihal32/asbuilt-inspector.git
cd asbuilt-inspector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Put the assignment data **next to** the repo, one folder per case:

```text
asbuilt-inspector/      this repo
data/
├── TestCase1/          BG_00.png (+ BG_00_TestImage*.png), FG_00.png, Mask_00_00.bmp, 0000.json
└── TestCase2/
```

Then run:

```bash
python -m asbuilt inspect ../data/TestCase2     # one case: annotated images + results.json in outputs/
python -m asbuilt report --data ../data         # the full report: HTML + PDF + JSON in outputs/
```

| Option | What it does |
|---|---|
| `--name`, `--reg`, `--college` | Author details printed on the report |
| `--repo URL` | Adds a link and QR code to the report |
| `--key PATH` | Answer key to score against (default `ground_truth/gt.json`; skipped if absent) |
| `--skip-stress` | Skips the stress test (saves about 2 minutes) |
| `--no-pdf` | Writes the HTML report only |
| `--deep` | Adds the optional DINOv2 appearance check (`pip install -r requirements-deep.txt`). A part that only appearance confirms goes to review, because appearance has no measured noise band. |

**Input formats.** Both naming schemes are read: `BG_00 / FG_00 / Mask_00` and
`<id>_Real / <id>_CAD / <id>_Mask / <id>_PartNamesToPixelMap.json`. Before inspecting, each case is
validated (mask values against the part list, image sizes). Warnings are printed; a case with an error
is skipped and its issues are written to `results.json`.

**PDF.** The PDF is printed with headless Google Chrome or Chromium. Without either, the HTML report is
kept and the run tells you how to print it by hand.

## How it works

```mermaid
flowchart LR
    A[Part list + mask<br/>CAD render + photo] --> B[Validate inputs]
    B --> C[Clean mask<br/>drop render speckle<br/>of hidden parts]
    C --> D[Align CAD outlines<br/>to photo edges]
    D --> E{Per-part evidence}
    E --> E1[Edge outline match]
    E --> E2[Erase and recheck]
    E --> E3[Second opinion:<br/>contrast + shape]
    E1 & E2 & E3 --> F[Decide outcome<br/>+ certainty from σ]
    F --> G[Report: PDF, HTML,<br/>results.json]
```

1. **Read and validate.** Part ids live in the mask's red channel, which is detected automatically.
2. **Clean the mask.** Hidden parts leak into the mask as 1–2 px render speckle. An opening plus a
   minimum solid size removes it, so hidden parts become *Not Inspectable* instead of *Missing*.
3. **Align.** One offset and scale is fitted for all outlines against the photo's edges, then a small
   search per part. This fit moves by up to 17 px between near-identical photos; the wobble is measured
   and included in σ ([`docs/ALIGNMENT_WOBBLE.md`](docs/ALIGNMENT_WOBBLE.md)).
4. **Edge evidence.** The CAD render is false-coloured, so colour is never compared. Do the photo's
   edges follow the CAD outline, in the right direction? Below the score and coverage lines → Missing.
5. **Erase and recheck.** Each found part is erased from the photo and searched for again. If the
   outline still matches, those edges belong to something else → Needs Review.
6. **Second opinion.** An independent classical check (local contrast and shape against bare-surface
   spots) runs on every part. If the edge check says Present and this one says Missing, the part goes
   to Needs Review. It never overturns a Missing call, because its evidence also fires on the edges of
   neighbouring parts.

## Part 2: right place, right size

Presence only needs an outline near the expected spot. Position and size need real-world geometry.
The proposed architecture (report page 4) adds it in five steps:

1. **Camera pose**: match CAD features to the image and solve PnP, so pixels map to millimetres.
2. **Find each real part**: instance segmentation trained on synthetic CAD renders, or SAM prompted
   with each projected CAD box.
3. **Match CAD to real**: pair expected parts with detected ones. Unpaired CAD part = missing; unpaired
   detection = extra or wrong part.
4. **Measure against tolerance**: centroid offset and fitted size in mm, compared with the BOM tolerance.
5. **Decide and act**: a non-conformance record per part, review cases to a person, reviewed cases
   fed back as training data.

**Proof of concept** ([`asbuilt/measure.py`](asbuilt/measure.py)): a bolt head is cut and pasted at known
offsets in the same photo and its position is measured again. The error is reported in px and in % of
the part's size. Millimetres are shown only as an extra, assuming the front heads are M10 (16 mm across
flats) and ignoring perspective. This checks that the measurement is self-consistent, not that it is
accurate on a real misplaced part.

## Project layout

```text
asbuilt/
├── dataset.py, validation.py           load either naming scheme; input checks
├── features.py                         mask cleaning, outlines, alignment, edge evidence
├── pipeline.py                         per-part edge decision (Inspector)
├── certainty.py, noise_sigma.json      certainty words from measured σ
├── visibility.py, detection.py,
│   classification.py                   the classical second opinion
├── combine.py                          four outcomes and the reconcile rule
├── evaluation.py, evaluate.py          answer-key scoring, synthetic stress test
├── synthetic.py, measure.py            erase or move a part; PS2 proof of concept
├── report.py, templates/               HTML/PDF report and results.json
├── deep.py                             optional DINOv2 check (--deep)
└── cli.py                              python -m asbuilt …
ground_truth/                           provisional answer key and its review notes
scripts/                                noise measurement and the development experiments
docs/                                   alignment wobble, second-opinion experiment results
tests/                                  pytest suite
```

## Tests

```bash
pytest -q
```

110 tests. The ones that need the assignment photos skip when `../data` is absent.

## Limits

- **Development set only.** No held-out photo exists, so the counts above are not a validation.
- **One view can't confirm edge-on parts.** They go to review; a second camera view or depth would settle them.
- **The alignment wobbles by up to 17 px** when one area of a photo is edited. This is included in σ, not fixed.
- **The second opinion is weak on face-on fasteners.** By shape alone it can't tell an empty hole from a
  bolt head ([`docs/STEP4_RESULTS.md`](docs/STEP4_RESULTS.md)), so it can only send a Present call to review.
- **The stress test is optimistic.** It erases parts with the same inpainting the inspector uses, which
  removes edges more cleanly than a real removal.
- **Size by scaling the CAD outline did not work** (a 15% larger head read as ×0.85). The PS2
  architecture replaces it with segmentation of the real part's pixels.

## Credits

- Rubik font by Hubert and Fischer, SIL Open Font License ([`asbuilt/assets/fonts/OFL.txt`](asbuilt/assets/fonts/OFL.txt)).
- DINOv2 by Meta AI (`facebook/dinov2-small`, Apache 2.0), downloaded from Hugging Face only with `--deep`.

**Author:** Muhammed Nihal KP · VIT Vellore
