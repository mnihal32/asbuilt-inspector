"""Load an inspection case: CAD render, part mask, part list and one or more real photos.

Two folder layouts are supported:

* the layout described in the assignment email::

      <id>_Real.jpeg   <id>_CAD.png   <id>_Mask.png   <id>_PartNamesToPixelMap.json

* the layout of the data actually shared::

      BG_00.png (+ BG_00_TestImage*.png)   FG_00.png   Mask_00_00.bmp   0000.json

The mask stores each part's StencilValue as a pixel value. Which channel holds it
is detected automatically (in the shared data it is the red channel).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass(frozen=True)
class Part:
    name: str
    value: int


@dataclass
class Case:
    name: str
    root: Path
    cad_path: Path
    mask_path: Path
    parts_path: Path
    parts: list[Part]
    real_paths: list[Path] = field(default_factory=list)

    def load_cad(self) -> np.ndarray:
        return _read_bgr(self.cad_path)

    def load_mask(self) -> np.ndarray:
        return decode_mask(_read_raw(self.mask_path), [p.value for p in self.parts])

    def load_real(self, path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
        """Read a real photo; resize to (w, h) of the mask if the sizes differ."""
        img = _read_bgr(path)
        if size is not None and (img.shape[1], img.shape[0]) != size:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        return img


def _read_raw(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # handles non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _read_bgr(path: Path) -> np.ndarray:
    img = _read_raw(path)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def decode_mask(raw: np.ndarray, values: list[int]) -> np.ndarray:
    """Return a 2-D label map from a mask image.

    For multi-channel masks, picks the channel whose pixel values best match the
    part StencilValues (the shared data uses the red channel; B and G are zero).
    """
    if raw.ndim == 2:
        return raw.astype(np.int32)
    wanted = np.array(sorted(set(values)), dtype=np.int64)
    best, best_hits = None, -1
    # OpenCV order is B, G, R(, A); try R first so ties resolve to red.
    for ch in (2, 1, 0):
        if ch >= raw.shape[2]:
            continue
        chan = raw[:, :, ch]
        hits = int(np.isin(chan, wanted).sum())
        if hits > best_hits:
            best, best_hits = chan, hits
    return best.astype(np.int32)


def load_parts(path: Path) -> list[Part]:
    """Parse the part list JSON: {"<mask file>": [{"Name":..,"StencilValue":..}, ...]} or a bare list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list)]
        if not lists:
            raise ValueError(f"No part list found in {path}")
        entries = lists[0]
    elif isinstance(data, list):
        entries = data
    else:
        raise ValueError(f"Unexpected JSON structure in {path}")

    parts = []
    for e in entries:
        keys = {k.lower(): v for k, v in e.items()}
        name = keys.get("name") or keys.get("partname")
        value = next((keys[k] for k in ("stencilvalue", "pixelvalue", "value", "stencil") if k in keys), None)
        if name is None or value is None:
            raise ValueError(f"Part entry missing name/value: {e}")
        parts.append(Part(str(name), int(value)))
    return parts


def _find(files: list[Path], pattern: str) -> list[Path]:
    rx = re.compile(pattern, re.IGNORECASE)
    return sorted(f for f in files if rx.search(f.name))


def discover_cases(folder: str | Path) -> list[Case]:
    """Find every inspection case in a folder (either naming layout)."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = [f for f in root.iterdir() if f.is_file()]
    images = [f for f in files if f.suffix.lower() in IMAGE_EXT]
    cases: list[Case] = []

    # Layout 1: <id>_Real / <id>_CAD / <id>_Mask / <id>_PartNamesToPixelMap.json
    for cad in _find(images, r"_CAD\.[a-z]+$"):
        stem = cad.name[: cad.name.lower().rindex("_cad")]
        mask = _find(images, rf"^{re.escape(stem)}_Mask\.[a-z]+$")
        js = _find(files, rf"^{re.escape(stem)}_PartNamesToPixelMap\.json$") or _find(files, rf"^{re.escape(stem)}.*\.json$")
        reals = _find(images, rf"^{re.escape(stem)}_Real.*\.[a-z]+$")
        if mask and js and reals:
            cases.append(Case(f"{root.name}/{stem}", root, cad, mask[0], js[0], load_parts(js[0]), reals))
    if cases:
        return cases

    # Layout 2: BG_* (real) / FG_* (CAD) / Mask_* / *.json
    cad = _find(images, r"^FG_.*")
    mask = _find(images, r"^Mask_.*")
    js = _find(files, r"\.json$")
    reals = _find(images, r"^BG_.*")
    if cad and mask and js and reals:
        # original photo first, then edited test images
        reals.sort(key=lambda p: (len(p.stem), p.stem))
        cases.append(Case(root.name, root, cad[0], mask[0], js[0], load_parts(js[0]), reals))
        return cases

    raise FileNotFoundError(
        f"No inspection case found in {root}. Expected <id>_Real/_CAD/_Mask/_PartNamesToPixelMap.json "
        "or BG_*/FG_*/Mask_*/*.json files."
    )


def photo_label(path: Path) -> str:
    """Human label for a real photo, e.g. 'BG_00_TestImage2.png' -> 'TestImage2'."""
    stem = path.stem
    m = re.search(r"(TestImage\d*)$", stem, re.IGNORECASE)
    if m:
        return m.group(1)
    return "Original photo"
