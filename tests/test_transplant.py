import numpy as np

from asbuilt.transplant import EditSpec, align_surface, apply_edit, blend_weight, parent_footprint


def _photo(seed=0):
    rng = np.random.default_rng(seed)
    g = 120 + rng.normal(0, 3, (400, 400))
    yy, xx = np.mgrid[:400, :400]
    g[(yy - 100) ** 2 + (xx - 100) ** 2 <= 30 ** 2] = 200       # a bright "head" at (100, 100)
    return np.repeat(np.clip(g, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def _spec(**kw):
    base = dict(kind="S", donor=(100.0, 100.0), target=(100.0, 100.0), r_eq=30.0, rot_k=0, grow=0.2,
                feather=4.0, shift=(0.0, 0.0), jpeg_q=None, noise=False, seed=0)
    base.update(kw)
    return EditSpec(**base)


def test_identity_sham_leaves_the_photo_unchanged():
    p = _photo()
    out, _ = apply_edit(p, _spec())
    assert np.abs(out.astype(int) - p.astype(int)).max() <= 1


def test_transplant_moves_the_part_and_leaves_the_donor_alone():
    p = _photo()
    out, _ = apply_edit(p, _spec(kind="P", target=(300.0, 300.0)))
    yy, xx = np.mgrid[:400, :400]
    at_target = (yy - 300) ** 2 + (xx - 300) ** 2 <= 20 ** 2
    at_donor = (yy - 100) ** 2 + (xx - 100) ** 2 <= 20 ** 2
    assert out[at_target].mean() > 190 and p[at_target].mean() < 130
    assert np.array_equal(out[at_donor], p[at_donor])


def test_blend_weight_is_one_inside_zero_outside_with_a_feathered_rim():
    w = blend_weight(101, 50.0, 50.0, radius=30.0, feather=6.0)
    assert w[50, 50] == 1.0 and w[50, 50 + 26] == 1.0
    assert w[50, 50 + 34] == 0.0
    assert 0.3 < w[50, 50 + 30] < 0.7


def _photo_with_plate_edge(seed=0):
    """Head at (100, 100), r = 30; the plate ends at y = 136 (1.2 x r below the centre), dark beyond."""
    p = _photo(seed)
    p[136:] = 40
    return p


def test_surface_guard_keeps_a_real_plate_edge_in_place_under_a_rotated_sham():
    """A 180-degree sham would move the plate edge from below the head to above it; the guard must not."""
    p = _photo_with_plate_edge()
    yy, xx = np.mgrid[:400, :400]
    beyond = (yy >= 134) & (np.hypot(xx - 100, yy - 100) <= 50)       # the edge and the dark side inside the blend reach
    above = (yy <= 64) & (np.hypot(xx - 100, yy - 100) <= 40)          # where the rotated edge would land
    plate = np.zeros((400, 400), bool)
    plate[:136] = True
    guarded, w = apply_edit(p, _spec(rot_k=2, grow=0.4), target_surface=plate)
    assert np.abs(guarded[beyond].astype(int) - p[beyond].astype(int)).max() <= 1
    assert np.abs(guarded[above].astype(int) - p[above].astype(int)).max() <= 1
    assert w[100, 100] == 1.0                                          # the head itself is still replaced


def test_without_the_guard_the_same_sham_moves_the_plate_edge():
    """Negative control for the test above: without the surface the pipeline does move the edge."""
    p = _photo_with_plate_edge()
    yy, xx = np.mgrid[:400, :400]
    above = (yy <= 64) & (np.hypot(xx - 100, yy - 100) <= 40)
    unguarded, _ = apply_edit(p, _spec(rot_k=2, grow=0.4))
    assert np.abs(unguarded[above].astype(int) - p[above].astype(int)).max() > 50


def test_align_surface_recovers_a_known_offset_of_the_plate_mask():
    """Photo plate ends at y = 136 and x = 330; the mask ends 9 px and 8 px early and is shifted back."""
    p = _photo_with_plate_edge()
    p[:, 330:] = 40
    mask = np.zeros((400, 400), bool)
    mask[:127, :322] = True
    shifted, (dx, dy) = align_surface(p, mask, centre=(290.0, 120.0), half=60)
    assert (dx, dy) == (8, 9)
    assert shifted[135, 329] and not shifted[136, 329] and not shifted[135, 330]


def test_align_surface_does_not_slide_along_a_straight_edge():
    """With only a horizontal edge in view, the sideways shift is unconstrained and must stay 0."""
    p = _photo_with_plate_edge()
    mask = np.zeros((400, 400), bool)
    mask[:127] = True
    _, (dx, dy) = align_surface(p, mask, centre=(250.0, 120.0), half=60)
    assert (dx, dy) == (0, 9)


def test_parent_footprint_fills_fastener_holes_and_slivers_but_not_the_outside():
    labels = np.zeros((100, 100), np.int32)
    labels[10:90, 10:90] = 2                     # plate
    labels[40:60, 40:60] = 7                     # fastener on it
    labels[30, 70] = 9                           # one-pixel sliver of a hidden part
    labels[10:90, 85:90] = 5                     # another part along the plate's edge, not enclosed
    fp = parent_footprint(labels, 2)
    assert fp[50, 50] and fp[30, 70] and fp[20, 20]
    assert not fp[50, 87] and not fp[5, 5]


def test_matched_noise_restores_noise_level_in_the_blend_rim():
    """Mixing two independent noise fields lowers their spread in the rim; the added noise restores it."""
    rng = np.random.default_rng(3)
    g = np.clip(120 + rng.normal(0, 6, (400, 400)), 0, 255).astype(np.uint8)
    p = np.repeat(g[..., None], 3, axis=2)
    spec = _spec(kind="P", donor=(100.0, 100.0), target=(300.0, 300.0), feather=40.0, noise=True)
    out, w = apply_edit(p, spec)
    rim = (w > 0.35) & (w < 0.65)
    assert rim.sum() > 500
    assert abs(out[..., 0][rim].astype(float).std() - 6.0) < 1.2
