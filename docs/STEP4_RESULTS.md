# Step 4 results: hole transplant (TestCase2 donors only)

**Verdict: the sham control failed in both runs. By the pre-registered rule, the H/P/E counts below
are reported as unreliable.** No further pipeline change is made in Step 4 (protocol amendment A1).

Detector frozen at the Step 3 "both" policy; file hashes in `outputs/step4*/manifest.json`. Counts
only: the edits come from 2 holes and 2 heads in one photo, and reuse the two holes the shape
checks were designed on.

## Outcomes

| Type | Edits | Run 1 (no confinement) | Run 2 (plate-confined, A1) | Expected |
|---|---|---|---|---|
| H: hole -> head position | 32 | 30 Missing, 1 NR, 1 Present | 29 Missing, 2 NR, 1 Present | Missing |
| P: head -> hole position | 32 | 15 Present, 17 NR, 0 Missing | 17 Present, 15 NR, 0 Missing | Present |
| E: bare plate -> head | 16 | 9 Missing, 7 NR | 8 Missing, 8 NR | Missing |
| S: sham | 32 | 5 changed | the same 5 changed (ids 38, 39, 67, 94, 95) | unchanged |
| B: bare -> bare | 16 | 0 parts changed | 0 parts changed | no change |
| J: JPEG only | 3 | 0 parts changed | 0 parts changed | no change |

Run 1 and run 2 give the same outcome on 127 of 131 edits.

## What the controls show

1. **The sham flips are the detector's own instability, not the plate edge.** Confining every edit
   to the aligned plate footprint (run 2) left all 16 bottom-head sham outcomes unchanged from run 1.
   Edit 67 (no rotation, sub-pixel shift, seam probe 1.25) flips M8_4 from Needs Review to Present.
2. **Where:** only the two bottom heads, M8_3 (Step 3: Present) and M8_4 (Step 3: Needs Review).
   Their ring-consistency margin sits near 0 (Step 3: +1.24 and -1.09; across shams -2.0 to +1.8),
   so small changes move them across the Present / Needs Review line.
3. **What kind:** every flip is Present <-> Needs Review. No sham produced or removed a Missing.
4. **Bare-surface edits:** 16/16 B edits and 3/3 JPEG re-encodes changed no part, although B edits
   leave a visible brightness step at the rim (seam probe about 1.9 even with noise and JPEG off).
   The detector does not react to an edit rim on bare plate.
5. **Gate (b) also failed**, at M8_1 (median seam 1.83) where no outcome changed: the rim brightness
   step from shading differences, not only rotation, raises the probe.

## The one wrong call (both runs): H edit 72, hole M8_2 -> head M8_3, rotated 90 degrees

The transplant itself is clean (seam 1.34). The hole has a light seat annulus. The fitted ring locked
onto its outer rim at 0.92 x r_eq, inside the head band, and the centre texture margin was +0.2,
just above 0, so "both" called it Present. This is the Step 3 weakness: ring position alone does not
separate holes from heads, and the inner-texture check is near its boundary here.
Run 1's explanation (a donor plate corner) was wrong; run 2 removed plate edges and the call stayed.

## What can and cannot be claimed

- Can claim, as an observation on these edits: a moved hole was never called Present except edit 72;
  a moved head was never called Missing; a bare-plate erase was never called Present.
- Cannot claim robustness: the control shows the Present / Needs Review boundary is unstable at two of
  four positions, and every hole donor is one of the two design holes.
- Erase at M8_3 gives Needs Review 6-7 of 8 times (rules R5/R7: gradient margin about +1.7 from the
  plate edge or rim), so the erase path is conservative there, not wrong.

## Reproduce

    python scripts/run_step4.py --data ../data --run 1     # outputs/step4
    python scripts/run_step4.py --data ../data --run 2     # outputs/step4_run2

Run 1 regenerated after the pipeline refactor: 0 differing fields across 131 rows.
