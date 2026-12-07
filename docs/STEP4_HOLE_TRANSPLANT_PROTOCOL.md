# Step 4 protocol: hole transplant and editing controls (prepared, not run)

**Status:** design only. Nothing here has been executed. Step 4 starts only after Step 3 is reviewed.

## Why this test exists

The edge-ring and inner-texture checks were proposed after looking at the two empty holes in
TestCase2 (`Bolts_M8_1`, `Bolts_M8_2`). Their result on those two holes is therefore not
independent validation. Step 4 asks a narrower question that the original images cannot answer:

> With the detector frozen, does the hole-vs-head decision survive moving a real hole or a real
> head to another position, rotating it and blending it differently, without the detector
> reacting to the edit itself?

It does **not** test new hole appearances: every hole donor is one of the same two holes.

## Frozen detector

- Freeze the code, the bands in `structure.py`, `Policy()` and every `Params()` value at one commit.
  Record the hash in the results. No change during Step 4. A change means a new Step 4 run, reported as such.
- The detector sees only the edited photo, the mask and the part list, as in Step 3.

## Donors and targets (TestCase2 only: same scale, lighting, blur and resampling history)

| Role | Parts |
|---|---|
| Hole donors | `Bolts_M8_1`, `Bolts_M8_2` (empty holes) |
| Head donors | `Bolts_M8_3`, `Bolts_M8_4` (present heads) |
| Targets | all four M8 positions |

A donor patch = the photo inside the donor's search region, re-centred on its fitted ring centre
(`ring_dx`, `ring_dy` from Step 3), so the transplant lands on the target's real position, not the
mask centre.

## Edit types

| Type | What is pasted | Expected outcome | Purpose |
|---|---|---|---|
| H: hole transplant | hole donor onto a head position | Missing (or Needs Review) | can a moved hole still be recognised |
| P: head transplant | head donor onto a hole position, or onto the other head | Present (or Needs Review) | can a moved head still be recognised |
| S: sham edit | each part's **own** patch pasted back onto itself through the identical pipeline | the Step 3 outcome, unchanged | does the editing pipeline alone change anything |
| B: bare-panel edit | a bare-plate patch (taken from the part's own null spots) onto a bare-plate spot away from every part | no part's outcome changes | does a pasted boundary on bare surface create a "part" |
| E: erase | a bare-plate patch over a present head | Missing via rule R4 | the erase path, reported in its own row |

## Controls against detecting edit boundaries

1. **Sham edits (S)** are the main control. If any sham changes an outcome, the detector is reacting
   to the pipeline, and every H/P result is reported as unreliable.
2. **Boundary not equal to search region.** Blend mask = donor footprint grown by a random 10-30% of
   r_eq, feathered by a random 2-8 px, shifted by a random sub-pixel offset of up to +/-3 px. The edit
   boundary therefore never coincides with the search region or the reference ring.
3. **Matched noise and re-encoding.** Add Gaussian noise matching the local residual level of the
   target area, then JPEG re-encode at a random quality of 85-95, for every edit type including S and B.
4. **Same pipeline for every type.** H, P, S, B and E use one code path. Only the donor changes.
5. **Boundary probe.** For every edit, also record the gradient energy in a 6 px band along the blend
   boundary relative to the reference ring. If the detector's outcomes correlate with this probe more
   than with the edit type, report it.

## Sample size

- Donor x target pairs, both directions, each with rotations of 0/90/180/270 degrees and 2 random
  boundary draws: about 32 H, 32 P, 32 S, 16 B, 16 E edits.
- These are **not** independent samples: they come from 2 holes and 2 heads in one photo.
  Report counts, never percentages, and never pool them with the original-image results.

## Reporting

- A separate table titled "Synthetic edits (TestCase2 donors only): optimistic upper bound".
- For each edit type: counts of Present / Missing / Needs Review, the number of sham edits that
  changed outcome, and the boundary-probe correlation.
- Every edit keeps its evidence panel and its random seed, so any result can be regenerated.

## Optional, reported separately if run

- **Cross-scene hole:** rescale a TC2 hole into a TC1 head position (TC1 has no holes). This changes
  scale, lighting and resampling, so it is a harder but less clean test. It goes in its own table.

## Known limits, stated in advance

- It reuses the two design holes. Success shows robustness to position, rotation and blending, not generalisation.
- TestCase1's heads (round top face, see Step 3) are the case the shape checks handle worst. TC2
  donors cannot test that.

## Appendix: run 2 change, declared before running (2026-12-07)

**Run 1 result (kept, reported as unreliable).** 5 of 32 sham edits changed outcome, so by the rule
above every H/P result of run 1 is unreliable. Diagnosis: the two bottom head positions sit about
1.37 x r_eq from the plate's bottom edge, inside the 1.2-1.4 x r_eq blend circle. The edit therefore
cut and (when rotated) moved the plate edge. Shams at the two top positions, whose blend circle stays
on the plate, were all unchanged with an invisible rim (probe 0.2-0.7). The one wrong H edit (72)
fitted its edge ring to the circular blend rim.

**Single change for run 2 (edit pipeline only; detector, policy and seeds unchanged).** Every edit is
confined to the parent surface: the blend weight is multiplied by the target's plate mask and by the
donor's (rotated, shifted) plate mask, each eroded by the feather width and then feathered, so no pixel
off the plate, and no plate edge, is changed or copied.

**Validity gate for run 2, fixed now.** Run 2's H/P/E results are reported as reliable only if
(a) no sham edit changes outcome and (b) the median boundary probe of the shams is at most 1.5 at
each of the four positions. Otherwise run 2 is reported as unreliable too.

### Amendment A1, made before run 2 was executed (2026-12-07)

Checking the edit weights on the real photo, with no detector run, showed the confinement above
cannot work as written:

1. The mask's plate edge lies up to 16 px from the photo's plate edge near the four M8 positions
   (measured along rays from each centre). Eroding by the feather width (2-8 px) does not cover that.
2. Slivers of hidden parts (washers, nuts, 60-130 px each) lie inside every M8 disc, so "plate mask"
   alone punches holes in the head area.
3. A tried alternative, stopping the blend at strong photo edges beyond 1.15 x r_eq, cut into the
   heads' lit side faces and left slivers of the original head under a hole transplant. Rejected.

**Confinement used in run 2 (replaces the paragraph above):**
- Surface = the plate's outer footprint: plate mask, closed by 5 px, every interior hole filled
  (`transplant.parent_footprint`).
- Aligned locally at each donor and target centre: the integer shift within +/-20 px that puts the
  footprint's outline inside the edit patch on the strongest photo gradient. Among shifts scoring within
  2% of the best, the smallest is taken, so a straight edge does not slide along itself
  (`transplant.align_surface`).
- Blend weight multiplied by a guard that is 0 off the aligned target surface and off the aligned,
  rotated and shifted donor surface, 0 within 2 px of either edge, and rising linearly to 1 over the
  edit's feather width (`transplant._surface_guard`).

**Probe used for the gate (replaces the probe in gate (b)).** Run 1's probe compared the blend rim with
bare surface outside the circle; with the guard, the rim runs along real plate edges, so that ratio no
longer measures the seam. Run 2's seam probe = mean gradient in the band 0.25 < w < 0.75 of the edited
photo divided by the same band in the original photo (1 = no added edge). Run 1's probe is still recorded.

**Gate for run 2 (unchanged in substance).** H/P/E results are reported as reliable only if (a) no sham
edit changes outcome, and (b) the median seam probe of the 8 shams at each of the four positions is
at most 1.5. Otherwise run 2 is reported as unreliable too, and no further pipeline change is made
in Step 4.

**Unchanged:** detector files and hashes, `Params()`, `Policy("both")`, seed 2026, edit list, random
draws, and blend circle sizes (1.2-1.4 x r_eq; at M8_3 the head's lit side face reaches about
1.4 x r_eq, so the smaller circles can leave a sliver of the original head; this is a known bias
towards Present / Needs Review for hole transplants).
