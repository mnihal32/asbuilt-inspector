# As-Built Inspector

Checks a photo of a real assembly against its CAD part list. For **every part in the JSON** it says
**present**, **missing**, **suspect** (outline there, but it doesn't look like the part), **unconfirmed**
(in view, but this photo can't prove it is there) or **not visible** from this camera angle, with a
confidence and the evidence. Present and absent parts are highlighted on
both the CAD render and the photo.

VizExperts AI Developer Intern assignment (PS1 working code, PS2 architecture + proof of concept).

## Results on the assignment data

| Check | Result |
|---|---|
| Answer key: 5 photos, 54 part decisions | **100%** correct, **7/7** real problems caught, **0** false alarms |
| Synthetic stress test: erase each component from the real photos | **13/17** caught, **3** unconfirmed (not called present), **1** missed, **0** unrelated false alarms |
| PS2 proof of concept: move a bolt by a known amount | measured within **0.6 to 0.9 mm** (noise floor 1.2 mm) |
| Speed | about 2 s per photo on a laptop |

The answer key is [`eval/answer_key.json`](eval/answer_key.json). It records what each photo really contains,
found by looking at the images: TestCase2's photo lacks its top two plate bolts; TestCase1's three
`TestImage` files are edited copies of the original (a bolt erased, a bolt pasted back as a turned, pixelated copy,
a bolt head scribbled over).

Four side fasteners (two per case) are thin and seen edge-on along the box silhouette. Their outline
matches the box's edges even with the part erased, so the inspector reports them **unconfirmed**
instead of present, and they are left out of the 54 scored decisions. In the stress test, three of them
come out unconfirmed after erasing; the fourth (`Hex head .028`) is still called present, because with
it erased its outline locks onto a neighbouring structure. The report says so plainly.

## Run it

```bash
pip install -r requirements.txt
python -m asbuilt inspect path/to/case                 # any case folder
python -m asbuilt report --data path/to/data --name "Your Name" --reg REG123
```

* `inspect` writes an annotated image per photo and `results.json` to `outputs/`.
* `report` builds the submission report: `outputs/report.html` (hover any outline for its evidence),
  `outputs/report.pdf` (4 pages, about 400 KB) and `results.json`. It also runs the answer key, the
  stress test and the PS2 demo.
* `--no-deep` skips the DINOv2 appearance check (no PyTorch needed); everything else still works.
* Both file-naming schemes are read: `*_Real/_CAD/_Mask` and `BG_00 / FG_00 / Mask_00`.
* The PDF is printed with headless Google Chrome or Chromium.

Tests: `pytest -q` (22 tests; the data-dependent ones skip when `../data` is absent).

## How it decides

1. **Read the part list and mask.** Part ids live in the mask's red channel; the channel is detected
   automatically.
2. **Clean the mask.** Parts hidden from this view still leak into the mask as 1–2 px render speckle.
   A morphological opening plus a minimum solid size removes it, so hidden parts are reported as
   *not visible* instead of *missing*.
3. **Align.** The mask is close to, not exactly on, the photo (about 6 px and 1.5% scale here). A global
   offset + scale fit of all outlines to the photo's edges, then a small per-part search, absorbs it.
4. **Edge evidence.** The CAD render is false-coloured, so colour is never compared. For each part:
   do the photo's edges follow the CAD outline, in the right direction? Score and coverage below the
   threshold → **missing**.
5. **Erase and recheck.** A matching outline is only trusted if it belongs to the part. Each found part
   is erased from the photo (inpainted where its outline matched) and its outline searched for again in
   a window twice as wide. If it still matches (score ≥ 0.75, coverage ≥ 0.82), the edges come from
   whatever the part lies along, so the part is **unconfirmed** unless its appearance (next step)
   vouches for it. Real parts keep at most 0.68 / 0.77 after erasing; the edge-on fasteners keep 0.81+.
6. **Appearance evidence (DINOv2).** A pasted patch or a scribble still has edges. DINOv2 patch features
   compare the CAD crop with the photo crop. Raw similarity varies a lot between parts, so each part is
   compared only with its **identical siblings in the same photo** (same part type, same size and shape
   in the CAD view). An odd one out (below 0.8× its siblings) → **suspect**, sent to a human.
7. **Confidence** is a logistic function of the distance to the threshold: 50% on the line, 99% at most.

Modules: `dataset.py` (loading), `features.py` (mask cleaning, outline templates, alignment, edge
evidence), `deep.py` (DINOv2), `pipeline.py` (decisions), `evaluate.py` (answer key, stress test),
`synthetic.py` (erase / move a part), `measure.py` (PS2 proof of concept), `visualize.py` + `report.py`
+ `templates/` (report).

## Requirement traceability

| # | Asked | Where |
|---|---|---|
| R1 | PS1 working sample code | `python -m asbuilt inspect <folder>` |
| R2 | Each part in the JSON → present / absent in the real image | every part gets a status, hidden ones *not visible*, never skipped (`pipeline.py`) |
| R3 | Highlight present parts in Real and CAD | green outlines on both views (report pages 1–2, annotated images) |
| R4 | Highlight absent parts in Real | red (missing) / amber (suspect) filled outlines, labels and evidence crops |
| R5 | PS2 architecture for correct location and dimensions | report page 4: pose → segmentation → CAD↔real matching → measurement vs tolerance, plus a working displacement demo (`measure.py`) |
| R6 | One file, max 1 MB | `outputs/report.pdf`, about 400 KB, bundles all of it |

## Limits

* Thin, edge-on parts along the box silhouette can't be confirmed from one view: they are reported
  unconfirmed, not present. A second view or depth would settle them. One erased part (`Hex head .028`)
  still reads present, because its outline then matches a neighbouring structure.
* Thresholds are tuned on 5 photos; a production threshold needs a larger labelled set. `synthetic.py`
  can generate one.
* The appearance check needs at least three identical parts in view. Unique parts are judged on their
  outline alone.
* PS2 size measurement by scaling the CAD outline did not work (a 15% larger head read as ×0.85); the
  architecture replaces it with segmentation of the real part's pixels.

## Credits

Rubik font by Hubert and Fischer, SIL Open Font License (`asbuilt/assets/fonts/OFL.txt`).
DINOv2 by Meta AI (`facebook/dinov2-small`, Apache 2.0), downloaded from Hugging Face on first use.
