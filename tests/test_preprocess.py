"""Tests for alpr.preprocess. Synthetic images only; no real data."""
import cv2
import numpy as np
import pytest

from alpr import preprocess as p


def _rgb(h=64, w=96, value=100):
    return np.full((h, w, 3), value, np.uint8)


def test_clahe_raises_contrast_keeps_shape_and_dtype():
    g = np.tile(np.linspace(100, 140, 96).astype(np.uint8), (64, 1))  # low-contrast ramp
    img = np.stack([g, g, g], -1)
    out = p.clahe(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.std() > img.std() * 1.5


def test_clahe_uses_rgb_channel_order():
    # Red (200,0,0) has a higher Lab L than blue (0,0,200) in RGB order (about 42 vs 29); swapped flags reverse that and shift a/b.
    img = np.zeros((64, 96, 3), np.uint8)
    img[:, :48, 0] = 200
    img[:, 48:, 2] = 200
    noise = np.random.default_rng(0).integers(0, 8, img.shape, dtype=np.uint8)
    img = img + noise  # texture so CLAHE has something to equalise
    out = p.clahe(img)
    lab_in, lab_out = (cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(int) for x in (img, out))
    assert lab_out[:, :48, 0].mean() > lab_out[:, 48:, 0].mean()                # red stays lighter than blue
    assert np.abs(lab_out[..., 1:] - lab_in[..., 1:]).mean() < 3                # chroma (a, b) preserved


def test_unsharp_flat_unchanged_edge_overshoots():
    assert np.array_equal(p.unsharp(_rgb()), _rgb())
    img = _rgb(value=100)
    img[:, 48:] = 150  # vertical step edge
    out = p.unsharp(img)
    assert out[:, 47].max() < 100 and out[:, 48].min() > 150  # undershoot / overshoot on both sides
    assert out.shape == img.shape and out.dtype == np.uint8


def test_apply_variants():
    img = np.random.default_rng(0).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    assert p.apply(img, "none") is img
    assert np.array_equal(p.apply(img, "both"), p.unsharp(p.clahe(img)))
    assert np.array_equal(p.apply(img, "sharpen"), p.unsharp(img))
    with pytest.raises(ValueError):
        p.apply(img, "bogus")


@pytest.mark.parametrize("bad", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32), np.zeros((0, 4, 3), np.uint8)])
def test_bad_image_raises(bad):
    with pytest.raises(ValueError):
        p.clahe(bad)


def _scene():
    img = np.zeros((200, 300, 3), np.uint8)
    quad = [(60, 50), (200, 70), (190, 120), (55, 100)]  # tilted plate region
    cv2.fillPoly(img, [np.array(quad, np.int32)], (255, 255, 255))
    return img, quad


def test_perspective_size_from_edges_and_content():
    img, quad = _scene()
    fb = np.zeros((5, 5, 3), np.uint8)
    out, reason = p.perspective_crop(img, quad, fb)
    assert reason == "warped"
    w = round(max(np.hypot(140, 20), np.hypot(135, 20)))
    h = round(max(np.hypot(5, 50), np.hypot(10, 50)))
    assert out.shape == (h, w, 3)
    assert (out[3:-3, 3:-3] > 200).all()  # interior is the white plate, inner margin absorbs edge antialiasing


def test_perspective_corner_order_does_not_matter():
    img, quad = _scene()
    fb = np.zeros((5, 5, 3), np.uint8)
    a, _ = p.perspective_crop(img, quad, fb)
    b, _ = p.perspective_crop(img, quad[2:] + quad[:2], fb)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("n", [3, 5, 6])
def test_perspective_non4_returns_fallback(n):
    img, _ = _scene()
    fb = np.full((7, 9, 3), 5, np.uint8)
    out, reason = p.perspective_crop(img, [(10 + i, 10 + 3 * i) for i in range(n)], fb)
    assert out is fb and reason == "not_4_points"


def test_perspective_degenerate_falls_back_with_reason():
    img, _ = _scene()
    fb = np.zeros((5, 5, 3), np.uint8)
    for poly in ([(10, 10)] * 4, [(0, 0), (10, 10), (20, 20), (30, 30)]):  # one point; collinear
        out, reason = p.perspective_crop(img, poly, fb)
        assert out is fb and reason == "degenerate"


def test_perspective_nonfinite_raises():
    img, _ = _scene()
    with pytest.raises(ValueError):
        p.perspective_crop(img, [(0, 0), (float("nan"), 1), (5, 5), (9, 0)], np.zeros((5, 5, 3), np.uint8))


def test_tight_box():
    assert p.tight_box([(10.2, 20.7), (50.1, 22.0), (52.9, 40.3), (11.0, 38.0)], 100, 80) == (10, 20, 53, 41)
    assert p.tight_box([(-3, -2), (10, -2), (10, 5)], 100, 80) == (0, 0, 10, 5)   # clipped to the image
    for bad in ([(5, 5), (5, 5), (5, 5)], [(0, 0), (float("nan"), 1), (5, 5)], [(0, 0), (9, 9)], [(200, 10), (210, 10), (210, 20)]):
        with pytest.raises(ValueError):
            p.tight_box(bad, 100, 80)
