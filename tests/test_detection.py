import numpy as np

from asbuilt.dataset import Part
from asbuilt.detection import measure_large_parts, measure_parts
from asbuilt.visibility import assess

PARTS = [Part("panel", 1), Part("bolt", 2)]


def _scene(bolt_present: bool, seed: int = 0, hole: bool = False):
    """A flat noisy panel; the mask says a 50 px bolt sits in the middle."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((420, 420), np.int32)
    labels[10:410, 10:410] = 1
    yy, xx = np.mgrid[:420, :420]
    disc = (yy - 210) ** 2 + (xx - 210) ** 2 <= 25 ** 2
    labels[disc] = 2
    gray = 100 + rng.normal(0, 2, labels.shape)
    if bolt_present:   # bright metal with stamped texture, slightly off the mask (misregistration)
        real = (yy - 214) ** 2 + (xx - 206) ** 2 <= 25 ** 2
        texture = 40 * ((xx // 4 + yy // 4) % 2) - 20
        gray[real] = 175 + texture[real]
    if hole:           # empty clearance hole: bright rim, smooth dark inside, 0.65 x the head radius
        d2 = (yy - 212) ** 2 + (xx - 208) ** 2
        gray[d2 <= 19 ** 2] = 165
        gray[d2 <= 16 ** 2] = 55 + rng.normal(0, 2, (d2 <= 16 ** 2).sum())
    photo = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    return photo, labels


def _bolt(photo, labels):
    vis = assess(labels, PARTS)
    (m,) = measure_parts(photo, labels, vis, names=["bolt"])
    return m


def test_present_bolt_stands_far_out_from_bare_panel():
    m = _bolt(*_scene(bolt_present=True))
    assert m.parent == "panel"
    assert m.n_null >= 8
    assert m.features["grad_ratio"] > 2
    assert m.features["bright_frac"] > 0.3
    assert m.z["grad_ratio"] > 5 and m.z["bright_frac"] > 5


def test_missing_bolt_looks_like_bare_panel():
    m = _bolt(*_scene(bolt_present=False))
    assert 0.8 < m.features["grad_ratio"] < 1.25
    assert abs(m.z["grad_ratio"]) < 3 and abs(m.z["bright_frac"]) < 3


def test_present_head_has_its_edge_ring_on_the_outline_and_a_textured_core():
    m = _bolt(*_scene(bolt_present=True))
    s = m.structure
    assert s["face_on"]
    assert 0.85 <= s["edge_ring_pos"] <= 1.20
    assert m.margin["edge_ring_consistency"] > 0      # more consistent than any bare-surface spot
    assert m.margin["core_ratio"] > 0                 # core more textured than bare surface


def test_empty_hole_differs_from_surface_but_is_not_head_shaped():
    m = _bolt(*_scene(bolt_present=False, hole=True))
    assert m.margin["grad_ratio"] > 0                 # contrast alone says "something is there"
    assert m.structure["edge_ring_pos"] < 0.85        # but the ring sits well inside the head outline
    assert m.margin["core_ratio"] <= 0                # and the inside is smooth


def test_large_part_outline_is_supported_only_when_the_photo_has_that_edge():
    labels = np.zeros((600, 600), np.int32)
    labels[150:450, 150:450] = 1
    labels[290:310, 290:310] = 2
    vis = assess(labels, PARTS)
    rng = np.random.default_rng(0)
    seen = np.where(labels > 0, 150, 60) + rng.normal(0, 2, labels.shape)
    flat = 100 + rng.normal(0, 2, labels.shape)
    to_bgr = lambda g: np.repeat(np.clip(g, 0, 255).astype(np.uint8)[..., None], 3, axis=2)  # noqa: E731
    (with_edge,) = measure_large_parts(to_bgr(seen), labels, vis)
    (no_edge,) = measure_large_parts(to_bgr(flat), labels, vis)
    assert with_edge.part == "panel" and with_edge.margin > 0 and with_edge.support > 0.9
    assert not no_edge.margin > 0


def test_large_parts_without_a_bigger_neighbour_are_not_measured():
    photo, labels = _scene(bolt_present=True)
    vis = assess(labels, PARTS)
    assert [m.part for m in measure_parts(photo, labels, vis)] == ["bolt"]
