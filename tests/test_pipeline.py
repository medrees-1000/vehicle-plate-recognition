"""Tests for alpr.pipeline. Synthetic images and fake detector / reader only; no real data, no models."""
import cv2
import numpy as np
import pytest

from alpr import pipeline as pl


def _img(h=100, w=200):
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = 10    # B
    img[..., 2] = 200   # R
    return img


def _det(boxes):
    # boxes: list of (conf, x1, y1, x2, y2) in pixels of a 200x100 image
    def f(img):
        h, w = img.shape[:2]
        c = np.array([b[0] for b in boxes], np.float32)
        xy = np.array([b[1:] for b in boxes], np.float32).reshape(-1, 4)
        n = np.array([[(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h] for _, x1, y1, x2, y2 in boxes], np.float32).reshape(-1, 4)
        return c, xy, n
    return f


def test_run_crops_with_ten_percent_margin_in_rgb_and_keeps_order():
    seen = []

    def reader(rgb):
        seen.append(rgb)
        return f"T{len(seen)}"

    out = pl.run(_img(), _det([(0.9, 50, 40, 150, 60), (0.5, 0, 0, 20, 10)]), reader)
    assert [p.text for p in out] == ["T1", "T2"] and [round(p.conf, 2) for p in out] == [0.9, 0.5]
    assert out[0].box == (50.0, 40.0, 150.0, 60.0)
    assert seen[0].shape == (24, 120, 3)                        # 100x20 box + 10 px / 2 px margins per side
    assert seen[0][0, 0].tolist() == [200, 0, 10]               # RGB, not BGR
    assert seen[1].shape[0] >= 10 and seen[1].shape[1] >= 20    # a box at the image corner is clipped, not dropped


def test_run_no_detections_returns_empty_without_calling_the_reader():
    def reader(rgb):
        raise AssertionError("reader must not be called")

    assert pl.run(_img(), _det([]), reader) == []


def test_run_rejects_bad_images_and_bad_detector_output():
    for bad in (np.zeros((0, 5, 3), np.uint8), np.zeros((5, 5), np.uint8), np.zeros((5, 5, 3), np.float32), "x"):
        with pytest.raises(ValueError):
            pl.run(bad, _det([]), lambda r: "")
    with pytest.raises(ValueError):
        pl.run(_img(), lambda img: (np.zeros(2), np.zeros((1, 4)), np.zeros((1, 4))), lambda r: "")


def test_read_image_missing_and_corrupt_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        pl.read_image(tmp_path / "none.jpg")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        pl.read_image(bad)


def test_read_image_reads_a_valid_file(tmp_path):
    p = tmp_path / "ok.png"
    cv2.imwrite(str(p), _img())
    assert pl.read_image(p).shape == (100, 200, 3)


def test_load_detector_validates_before_importing_anything(tmp_path):
    with pytest.raises(ValueError):
        pl.load_detector(tmp_path / "w.pt", conf=1.5)
    with pytest.raises(FileNotFoundError):
        pl.load_detector(tmp_path / "w.pt")


def test_declared_settings():
    assert (pl.IMGSZ, pl.CONF, pl.IOU) == (640, 0.41, 0.6)


def test_run_accepts_a_reader_that_gives_a_confidence():
    out = pl.run(_img(), _det([(0.9, 50, 40, 150, 60), (0.8, 0, 0, 20, 10)]), lambda rgb: ("AB1", 0.75) if rgb.shape[1] > 100 else ("", None))
    assert [(p.text, p.reader_conf) for p in out] == [("AB1", 0.75), ("", None)]
    assert pl.run(_img(), _det([(0.9, 50, 40, 150, 60)]), lambda rgb: "X")[0].reader_conf is None
