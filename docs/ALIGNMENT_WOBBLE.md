# Known limit: the global alignment moves when one small area is edited

Decision D4, option A (2026-12-07): keep the pooled estimator (`features.estimate_alignment`),
disclose the wobble, and include it in the measured score noise that sets the certainty bands.

## Measured (TestCase1, 4 copies of one photo)

- The TestImages are copies of `BG_00.png`: 99.1% of pixels are identical (0.37% differ by more
  than 30 grey levels), so the true photo-vs-CAD alignment is the same on all four.
- Estimated alignment: `BG_00` and `TestImage3` scale 1.015, shift (-2, 6); `TestImage` and
  `TestImage2` scale 1.005, shift (-8, 14) and (-8, 13). At part centres that is up to 17 px.
- Effect on unedited parts: the largest coverage change is 0.107 (TestImage, `.028` and
  `M8_nuts_3`, 364-402 px from the edit, with unchanged pixels). On TestImage2 it is 0.032.
  TestImage3's 0.090 is `large_washer_4`, 17 px from the scribble, which the edit touches.

## Tried and dropped

| Attempt | Max shift difference at part centres | Unedited-part coverage change |
|---|---|---|
| Pooled estimator (kept) | 17.0 px | up to 0.107 |
| Per-part shifts + trimmed shift/scale fit | 5.7 / 13.0 px | not measured |
| Equal-weight score, worst 20% of parts dropped | 9.2 px | up to 0.091 |
| Per-part search every 1 px instead of 2 | (alignment unchanged) | up to 0.089 |

Per-part shifts were unusable: in a +/-26 px window a nut's outline locks onto its washer's edges.
Untested hypothesis for the remaining drift: each part searches only +/-9 px around the global
fit, so a 9-17 px move changes which patch thin parts search.
