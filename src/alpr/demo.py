"""Local CPU Gradio demo of the pipeline (detector (3) + fast-plate-ocr, no preprocessing; M6). Local only: 127.0.0.1, no share link.

Run:  python -m alpr.demo --weights PATH_TO_best.pt        (needs `uv sync --extra pipeline --extra demo`; the weights are not distributed)
Privacy: no example images, no flagging, no analytics, nothing is logged. Gradio itself writes each uploaded and each returned image to its cache
directory; here that is a private temporary directory created at start, emptied every minute of files older than a minute, and deleted on exit.
The fast-plate-ocr weights licence is unstated. The logic is alpr.pipeline's; this module only draws, tabulates and times.
Self-check: uv run pytest tests/test_demo.py
"""
import argparse
import os
import tempfile
import time
from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np

from alpr import pipeline

# Numbers from the PLAN.md M5-1 entries (detector (3) + fast-plate-ocr, `none` crops, matched plates and all labelled plates counted): US 55 of 65 = 0.8462, UC3M 253 of 491 = 0.5153.
NOTE = ("fast-plate-ocr read about 85% of the confirmed US test plates exactly (55 of 65) and about 50% of the Spanish test plates (253 of 491), "
        "end to end after detection. Single run, CPU, no preprocessing. The fast-plate-ocr weights licence is unstated.")
COLUMNS = ["#", "Plate text", "Detector confidence", "Reader confidence (lowest character)"]
MAX_SIDE = 1600   # the returned image is shrunk to this long side so that very large photos stay quick to display


class Result(NamedTuple):
    image: np.ndarray | None   # RGB, boxes drawn
    rows: list[list]
    message: str
    timing: str


def process(img_rgb: np.ndarray | None, detector: pipeline.Detector, reader: pipeline.Reader) -> Result:
    """One photo (RGB uint8 array as Gradio gives it) -> annotated image, one table row per plate, a message and the timing line. The input is not modified."""
    if img_rgb is None:
        return Result(None, [], "Upload a photo first.", "")
    if not isinstance(img_rgb, np.ndarray) or img_rgb.dtype != np.uint8 or img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.size == 0:
        raise ValueError("expected a non-empty uint8 RGB array of shape (H, W, 3)")
    spent = {"detect": 0.0, "read": 0.0}

    def timed(name, f):
        def g(*a):
            t = time.perf_counter()
            try:
                return f(*a)
            finally:
                spent[name] += time.perf_counter() - t
        return g

    t0 = time.perf_counter()
    plates = pipeline.run(np.ascontiguousarray(img_rgb[:, :, ::-1]), timed("detect", detector), timed("read", reader))   # pipeline works on BGR
    total = time.perf_counter() - t0
    timing = f"Detect {spent['detect'] * 1e3:.0f} ms | read {spent['read'] * 1e3:.0f} ms | total {total * 1e3:.0f} ms (CPU, this machine; includes cropping)"
    h, w = img_rgb.shape[:2]
    k = min(1.0, MAX_SIDE / max(h, w))
    shown = cv2.resize(img_rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else img_rgb.copy()
    th = max(2, round(max(shown.shape[:2]) / 400))
    for i, p in enumerate(plates, 1):
        x1, y1, x2, y2 = (round(v * k) for v in p.box)
        cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), th)
        cv2.putText(shown, str(i), (x1, max(y1 - th, 12 * th)), cv2.FONT_HERSHEY_SIMPLEX, th * 0.6, (0, 255, 0), th)
    rows = [[i, p.text or "(nothing read)", f"{p.conf:.2f}", "n/a" if p.reader_conf is None else f"{p.reader_conf:.2f}"] for i, p in enumerate(plates, 1)]
    message = "No plate found." if not plates else f"{len(plates)} plate{'s' if len(plates) > 1 else ''} found."
    return Result(shown, rows, message, timing)


def build_ui(detector: pipeline.Detector, reader: pipeline.Reader):
    """The Gradio app (import of gradio happens here). One image, one button; no examples, no flagging, no analytics, no API endpoint."""
    import gradio as gr
    with gr.Blocks(title="ALPR demo (local)", analytics_enabled=False, delete_cache=(60, 60)) as ui:
        gr.Markdown("# Licence plate demo (local)")
        gr.Markdown(NOTE)
        inp = gr.Image(type="numpy", sources=["upload"], image_mode="RGB", label="Photo")
        btn = gr.Button("Find and read plates", variant="primary")
        out_img = gr.Image(label="Detections", interactive=False)
        msg = gr.Markdown()
        table = gr.Dataframe(headers=COLUMNS, interactive=False, visible=False)
        timing = gr.Markdown()

        def handler(img):
            r = process(img, detector, reader)
            return r.image, gr.Dataframe(value=r.rows, headers=COLUMNS, visible=bool(r.rows)), r.message, r.timing

        btn.click(handler, inp, [out_img, table, msg, timing], api_visibility="private")
    return ui


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Local CPU demo: detector (3) + fast-plate-ocr. The weights are not distributed with this repo.")
    ap.add_argument("--weights", required=True, help="path to the detector weights (.pt or .onnx)")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args(argv)
    os.environ["YOLO_OFFLINE"] = "1"                 # Ultralytics: skip its online check (it only ever sends error reports from its own `yolo` CLI)
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    detector = pipeline.load_detector(a.weights)
    reader = pipeline.load_reader(with_confidence=True)
    with tempfile.TemporaryDirectory(prefix="alpr_demo_") as tmp:
        os.environ["GRADIO_TEMP_DIR"] = tmp   # before gradio is imported: uploads and results go here, not into the system temp or the repo
        ui = build_ui(detector, reader)
        ui.launch(server_name="127.0.0.1", server_port=a.port, share=False, inbrowser=False, footer_links=["gradio"])


if __name__ == "__main__":
    main()
