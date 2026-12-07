import cv2
import numpy as np

from asbuilt.structure import fit_ring, footprint, radial_peaks


def _hexagon(size=200, r=60, angle=0.0):
    m = np.zeros((size, size), np.uint8)
    pts = [(size / 2 + r * np.cos(angle + k * np.pi / 3), size / 2 + r * np.sin(angle + k * np.pi / 3)) for k in range(6)]
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def _gradients(gray):
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)


def _ring(gray, cx=120, cy=120, r_eq=40):
    gx, gy = _gradients(gray)
    return fit_ring(radial_peaks(gx, gy, cx, cy, r_eq), cx, cy, r_eq)


def test_hexagon_footprint_is_face_on():
    fp = footprint(_hexagon(angle=0.3))
    assert fp.face_on
    assert abs(fp.r_eq - 60 * np.sqrt(3 * np.sqrt(3) / (2 * np.pi))) < 2   # equal-area radius of the hexagon


def test_crescent_and_sliver_footprints_are_not_face_on():
    yy, xx = np.mgrid[:200, :200]
    outer = (yy - 100) ** 2 + (xx - 100) ** 2 <= 70 ** 2
    inner = (yy - 90) ** 2 + (xx - 100) ** 2 <= 50 ** 2
    assert not footprint(outer & ~inner).face_on          # washer ring partly hidden by a head
    sliver = np.zeros((200, 200), bool)
    sliver[40:160, 90:110] = True
    assert not footprint(sliver).face_on                   # bolt head seen from the side


def test_filled_disc_puts_the_edge_ring_at_its_outline():
    yy, xx = np.mgrid[:240, :240]
    gray = np.full((240, 240), 90.0)
    gray[(yy - 120) ** 2 + (xx - 120) ** 2 <= 40 ** 2] = 180
    ring = _ring(gray)
    assert abs(ring.position - 1.0) < 0.06 and ring.consistency > 0.9


def test_off_centre_disc_is_still_found_and_its_centre_recovered():
    """Misregistration: the real head sits 10 px (0.25 x r_eq) away from the mask centre."""
    yy, xx = np.mgrid[:240, :240]
    gray = np.full((240, 240), 90.0)
    gray[(yy - 128) ** 2 + (xx - 114) ** 2 <= 40 ** 2] = 180
    ring = _ring(gray)
    assert abs(ring.position - 1.0) < 0.06 and ring.consistency > 0.9
    assert abs(ring.cx - 114) < 2 and abs(ring.cy - 128) < 2


def test_empty_hole_puts_the_edge_ring_well_inside_the_expected_outline():
    yy, xx = np.mgrid[:240, :240]
    gray = np.full((240, 240), 150.0)
    gray[(yy - 120) ** 2 + (xx - 120) ** 2 <= 26 ** 2] = 70     # hole of 0.65 x the expected head radius
    ring = _ring(gray)
    assert abs(ring.position - 0.65) < 0.06 and ring.consistency > 0.9


def test_bare_noisy_surface_has_no_consistent_ring():
    gray = 120 + np.random.default_rng(1).normal(0, 3, (240, 240))
    assert _ring(gray).consistency < 0.5
