"""Visibility: can a listed part be judged from this camera view at all?

Decided from the part mask alone, before looking at the photo:

* ``not_in_view``     the part has no pixels in the mask (hidden in this view).
* ``not_inspectable`` the part has pixels, but no solid region big enough to judge.
                      In the shared data these parts exist only as scattered
                      1-2 px edge fragments (zero pixels with a uniform 3x3
                      neighbourhood), e.g. TestCase2 "Small_Washer_2": 1,513 px
                      in 263 pieces.
* ``inspectable``     the part has a solid region of at least ``min_solid_px``.

"Solid" means the pixel and all 8 neighbours carry the part's label (a 3x3
erosion). ``min_solid_px`` is a design parameter, not a fitted value: on the
shared data every fragment-only part has 0 solid pixels and the smallest
inspectable part has 2,777, so any value from 1 to about 2,700 gives the same
split. 400 px (about 20x20) is the default because a smaller region cannot
support the texture statistics used by the detector.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .dataset import Part

MIN_SOLID_PX = 400
_K3 = np.ones((3, 3), np.uint8)


@dataclass(frozen=True)
class PartVisibility:
    name: str
    value: int
    status: str                       # not_in_view | not_inspectable | inspectable
    raw_px: int                       # all mask pixels with this label
    pieces: int                       # 8-connected pieces of those pixels
    largest_solid_px: int             # area of the largest solid (eroded) component
    bbox: tuple[int, int, int, int] | None = None   # main region x0, y0, x1, y1 (end-exclusive)
    region: np.ndarray | None = field(default=None, compare=False, repr=False)  # bool, bbox-sized

    @property
    def inspectable(self) -> bool:
        return self.status == "inspectable"

    @property
    def size(self) -> int:
        """Largest side of the main region in pixels (0 if none)."""
        if self.bbox is None:
            return 0
        x0, y0, x1, y1 = self.bbox
        return max(x1 - x0, y1 - y0)

    def full_mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Main region as a full-image boolean mask."""
        out = np.zeros(shape, bool)
        if self.bbox is not None:
            x0, y0, x1, y1 = self.bbox
            out[y0:y1, x0:x1] = self.region
        return out


def assess(labels: np.ndarray, parts: list[Part], min_solid_px: int = MIN_SOLID_PX) -> list[PartVisibility]:
    """Classify every listed part's visibility from the label map (one record per part, in order)."""
    h, w = labels.shape
    out: list[PartVisibility] = []
    for part in parts:
        mk = labels == part.value
        raw = int(mk.sum())
        if raw == 0:
            out.append(PartVisibility(part.name, part.value, "not_in_view", 0, 0, 0))
            continue

        ys, xs = np.nonzero(mk)
        cy0, cy1 = max(ys.min() - 1, 0), min(ys.max() + 2, h)
        cx0, cx1 = max(xs.min() - 1, 0), min(xs.max() + 2, w)
        crop = mk[cy0:cy1, cx0:cx1].astype(np.uint8)
        pieces = cv2.connectedComponents(crop, connectivity=8)[0] - 1

        solid = cv2.erode(crop, _K3, borderType=cv2.BORDER_REPLICATE)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
        if n <= 1:
            out.append(PartVisibility(part.name, part.value, "not_inspectable", raw, pieces, 0))
            continue

        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        largest = int(stats[best, cv2.CC_STAT_AREA])
        # Main region = largest solid core grown back by one pixel, limited to the part's own pixels.
        region = (cv2.dilate((lab == best).astype(np.uint8), _K3) > 0) & (crop > 0)
        rys, rxs = np.nonzero(region)
        ry0, ry1, rx0, rx1 = rys.min(), rys.max() + 1, rxs.min(), rxs.max() + 1
        bbox = (int(cx0 + rx0), int(cy0 + ry0), int(cx0 + rx1), int(cy0 + ry1))
        status = "inspectable" if largest >= min_solid_px else "not_inspectable"
        out.append(PartVisibility(part.name, part.value, status, raw, pieces, largest,
                                  bbox, region[ry0:ry1, rx0:rx1].copy()))
    return out
