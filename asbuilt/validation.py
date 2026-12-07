"""Validation: refuse inputs that would make the inspection silently wrong.

Errors stop the run; warnings are printed and recorded in the output.

Checked:
* part list: duplicate StencilValues (error), duplicate names (warning)
* mask: empty (error); pixel values with no entry in the part list (error);
  several colour channels carrying different ids (warning: the channel choice
  in ``dataset.decode_mask`` may be wrong)
* sizes: CAD render vs mask (warning: display only); photo vs mask. The method
  assumes the photo is in the CAD/mask camera view, so a photo with the same
  aspect ratio is resized (warning) and a different aspect ratio is an error.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .dataset import Case, Part, _read_raw, decode_mask


@dataclass(frozen=True)
class Issue:
    level: str      # "error" | "warning"
    code: str
    message: str


def validate(raw_mask: np.ndarray, parts: list[Part], cad_shape: tuple[int, int],
             photo_shapes: dict[str, tuple[int, int]]) -> list[Issue]:
    issues: list[Issue] = []
    values = [p.value for p in parts]

    dup_vals = sorted(v for v, n in Counter(values).items() if n > 1)
    if dup_vals:
        issues.append(Issue("error", "duplicate_stencil_value", f"StencilValues used by more than one part: {dup_vals}"))
    dup_names = sorted(n for n, k in Counter(p.name for p in parts).items() if k > 1)
    if dup_names:
        issues.append(Issue("warning", "duplicate_part_name", f"Part names listed more than once: {dup_names}"))

    labels = decode_mask(raw_mask, values)
    present = set(np.unique(labels).tolist()) - {0}
    if not present:
        issues.append(Issue("error", "empty_mask", "The mask contains no part pixels."))
    unknown = sorted(present - set(values))
    if unknown:
        issues.append(Issue("error", "unknown_mask_value", f"Mask values with no part in the list: {unknown}"))

    if raw_mask.ndim == 3:
        for ch in range(min(raw_mask.shape[2], 3)):          # ignore alpha
            chan = raw_mask[:, :, ch]
            if chan.any() and not np.array_equal(chan.astype(np.int32), labels):
                issues.append(Issue("warning", "ambiguous_mask_channels",
                                    f"Mask channel {'BGR'[ch]} holds ids that differ from the channel used."))
                break

    mh, mw = labels.shape
    if tuple(cad_shape) != (mh, mw):
        issues.append(Issue("warning", "cad_size_mismatch", f"CAD render {cad_shape} vs mask {(mh, mw)}; CAD is only displayed."))
    for name, (ph, pw) in photo_shapes.items():
        if (ph, pw) == (mh, mw):
            continue
        if abs(pw / ph - mw / mh) / (mw / mh) <= 0.01:
            issues.append(Issue("warning", "photo_resized",
                                f"{name}: {pw}x{ph} resized to the mask size {mw}x{mh}."))
        else:
            issues.append(Issue("error", "photo_aspect_mismatch",
                                f"{name}: {pw}x{ph} has a different aspect ratio from the mask {mw}x{mh}; "
                                "it cannot be in the CAD camera view."))
    return issues


def validate_case(case: Case) -> list[Issue]:
    """Validate a discovered case by reading its files."""
    raw = _read_raw(case.mask_path)
    cad_shape = _read_raw(case.cad_path).shape[:2]
    photos = {p.name: _read_raw(p).shape[:2] for p in case.real_paths}
    return validate(raw, case.parts, cad_shape, photos)
