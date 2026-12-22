"""Detect -> crop -> OCR (M5): detector (3) at imgsz 640 and conf 0.41 (PLAN.md, M5-1) with fast-plate-ocr, no preprocessing.

CLI:  python -m alpr.pipeline IMAGE --weights best.pt [--json]      (one line per plate: x1 y1 x2 y2 det_conf text)
`ultralytics` and `fast-plate-ocr` are imported only when the real models are loaded (not core dependencies); the fast-plate-ocr weights licence is unstated.
Self-check: uv run pytest tests/test_pipeline.py
"""
import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from alpr import uslabels

IMGSZ, CONF, IOU = 640, 0.41, 0.6          # PLAN.md: M5-1 (conf by rule (c) on validation), NMS iou as in M2-1
FASTPLATE_MODEL = "cct-s-v2-global-model"

# detector(img_bgr) -> (conf (n,), xyxy (n, 4) pixels, xywhn (n, 4) normalised); reader(img_rgb) -> text, or (text, confidence or None)
Detector = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]
Reader = Callable[[np.ndarray], str | tuple[str, float | None]]


@dataclass(frozen=True)
class Plate:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the input image
    conf: float
    text: str
    reader_conf: float | None = None  # lowest per-character probability of the characters read, if the reader gives one


def read_image(path: str | Path) -> np.ndarray:
    """BGR uint8 image as cv2 reads it (EXIF orientation applied). Raises FileNotFoundError or ValueError (missing, corrupt or empty file)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: not a file")
    img = cv2.imread(str(p))
    if img is None or img.ndim != 3 or img.size == 0:
        raise ValueError(f"{p}: cannot be read as an image")
    return img


def run(img_bgr: np.ndarray, detector: Detector, reader: Reader) -> list[Plate]:
    """Detect plates, crop each predicted box plus a 10% margin per side (`uslabels.crop_box`, as the M2-2 crops), read each crop. Detector order is kept."""
    if not isinstance(img_bgr, np.ndarray) or img_bgr.dtype != np.uint8 or img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.size == 0:
        raise ValueError("expected a non-empty uint8 BGR array of shape (H, W, 3)")
    h, w = img_bgr.shape[:2]
    conf, xyxy, xywhn = detector(img_bgr)
    if not (len(conf) == len(xyxy) == len(xywhn)):
        raise ValueError("detector returned arrays of different lengths")
    plates = []
    for c, b, n in zip(conf, xyxy, xywhn):
        x1, y1, x2, y2 = uslabels.crop_box(tuple(float(v) for v in n), w, h)
        crop = np.ascontiguousarray(img_bgr[y1:y2, x1:x2, ::-1])   # RGB, as the reader expects
        out = reader(crop)
        text, rconf = out if isinstance(out, tuple) else (out, None)
        plates.append(Plate(box=tuple(float(v) for v in b), conf=float(c), text=text, reader_conf=rconf))
    return plates


def load_detector(weights: str | Path, conf: float = CONF, imgsz: int = IMGSZ, iou: float = IOU) -> Detector:
    """Ultralytics detector on the CPU (a .pt, or an exported .onnx)."""
    if not 0 < conf < 1:
        raise ValueError(f"conf {conf} must be in (0, 1)")
    if not Path(weights).is_file():
        raise FileNotFoundError(f"{weights}: not a file")
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("the detector needs `ultralytics` (not a core dependency)") from e
    model = YOLO(str(weights), task="detect")

    def detect(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device="cpu", verbose=False)[0].boxes
        return b.conf.cpu().numpy(), b.xyxy.cpu().numpy(), b.xywhn.cpu().numpy()

    return detect


def load_reader(with_confidence: bool = False) -> Reader:
    """fast-plate-ocr `cct-s-v2-global-model` on the CPU (downloads the model on first use). Its weights licence is unstated.
    with_confidence: the reader returns (text, lowest probability among the characters read; None if nothing was read)."""
    try:
        from fast_plate_ocr import LicensePlateRecognizer
    except ImportError as e:
        raise ImportError("the reader needs `fast-plate-ocr[onnx]` (not a core dependency)") from e
    eng = LicensePlateRecognizer(FASTPLATE_MODEL, device="cpu")
    if eng.config.image_color_mode != "rgb":
        raise ValueError("the reader model is not an rgb model: crops would need converting")
    if not with_confidence:
        return lambda rgb: eng.run_one(rgb).plate

    def read(rgb: np.ndarray) -> tuple[str, float | None]:
        r = eng.run_one(rgb, return_confidence=True)
        n = len(r.plate)   # char_probs has one value per slot; trailing pad slots are not part of the text
        return r.plate, (float(np.min(r.char_probs[:n])) if n and r.char_probs is not None else None)

    return read


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Detect plates in one image and read them (CPU). The fast-plate-ocr weights licence is unstated.")
    ap.add_argument("image")
    ap.add_argument("--weights", required=True, help="detector weights (.pt or .onnx); not distributed with this repo")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--json", action="store_true", help="print a JSON list instead of tab-separated lines")
    a = ap.parse_args(argv)
    img = read_image(a.image)
    plates = run(img, load_detector(a.weights, conf=a.conf), load_reader())
    if a.json:
        print(json.dumps([asdict(p) for p in plates]))
    else:
        for p in plates:
            print("\t".join([*(f"{v:.1f}" for v in p.box), f"{p.conf:.3f}", p.text]))


if __name__ == "__main__":
    main()
