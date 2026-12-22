"""Tests for alpr.demo. Synthetic images and fake detector / reader only; no real data, no models."""
import numpy as np
import pytest

from alpr import demo


def _img(h=100, w=200):
    return np.full((h, w, 3), 20, np.uint8)


def _det(boxes):
    # boxes: list of (conf, x1, y1, x2, y2) in pixels
    def f(img):
        h, w = img.shape[:2]
        c = np.array([b[0] for b in boxes], np.float32)
        xy = np.array([b[1:] for b in boxes], np.float32).reshape(-1, 4)
        n = np.array([[(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h] for _, x1, y1, x2, y2 in boxes], np.float32).reshape(-1, 4)
        return c, xy, n
    return f


def test_one_plate_row_boxes_drawn_and_timing():
    img = _img()
    before = img.copy()
    r = demo.process(img, _det([(0.9, 50, 40, 150, 60)]), lambda rgb: ("AB12", 0.834))
    assert r.rows == [[1, "AB12", "0.90", "0.83"]] and r.message == "1 plate found."
    assert r.image.shape == img.shape and r.image.dtype == np.uint8
    assert (r.image != before).any() and r.image[40, 100].tolist() == [0, 255, 0]   # a green box edge, RGB order
    assert np.array_equal(img, before), "the input must not be modified"
    assert r.timing.startswith("Detect ") and "read " in r.timing and "total " in r.timing and " ms" in r.timing


def test_no_plate_gives_a_message_and_no_rows_and_no_reader_call():
    def reader(rgb):
        raise AssertionError("reader must not be called")

    r = demo.process(_img(), _det([]), reader)
    assert r.message == "No plate found." and r.rows == [] and r.image.shape == (100, 200, 3)


def test_two_plates_numbered_in_detector_order_with_reader_without_confidence():
    r = demo.process(_img(), _det([(0.8, 10, 10, 60, 30), (0.5, 100, 50, 190, 90)]), lambda rgb: "" if rgb.shape[1] < 70 else "XY9")
    assert r.rows == [[1, "(nothing read)", "0.80", "n/a"], [2, "XY9", "0.50", "n/a"]] and r.message == "2 plates found."


def test_large_photo_is_shrunk_and_boxes_scale():
    r = demo.process(_img(2000, 4000), _det([(0.9, 1000, 800, 3000, 1000)]), lambda rgb: "A")
    assert max(r.image.shape[:2]) == demo.MAX_SIDE and r.rows[0][1] == "A"


def test_missing_and_bad_input():
    assert demo.process(None, _det([]), lambda r: "").message == "Upload a photo first."
    for bad in (np.zeros((0, 5, 3), np.uint8), np.zeros((5, 5), np.uint8), np.zeros((5, 5, 3), np.float32)):
        with pytest.raises(ValueError):
            demo.process(bad, _det([]), lambda r: "")


def test_note_uses_the_plan_numbers_and_states_the_licence():
    assert "55 of 65" in demo.NOTE and "253 of 491" in demo.NOTE and "unstated" in demo.NOTE


def test_ui_builds_without_examples_api_or_analytics():
    gr = pytest.importorskip("gradio")
    ui = demo.build_ui(_det([]), lambda rgb: "")
    assert isinstance(ui, gr.Blocks) and ui.analytics_enabled is False
    assert not any(getattr(b, "examples", None) for b in ui.blocks.values())
