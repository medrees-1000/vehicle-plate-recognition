"""Reader preprocessing (M2-2b): CLAHE, unsharp mask, perspective correction. Settings are those declared in PLAN.md (Reader preprocessing).

Images are uint8 RGB arrays of shape (H, W, 3). No resizing anywhere. Notebooks print `cv2.__version__` next to the results.
Self-check: uv run pytest tests/test_preprocess.py
"""
import cv2
import numpy as np

CLIP_LIMIT, TILES = 2.0, (8, 8)  # CLAHE on the L channel (Lab)
SIGMA, AMOUNT = 1.0, 1.0         # unsharp mask
VARIANTS = ("none", "clahe", "sharpen", "both")  # "both" = CLAHE, then sharpening


def _check(img: np.ndarray) -> None:
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        raise ValueError("expected a non-empty uint8 RGB array of shape (H, W, 3)")


def clahe(img: np.ndarray) -> np.ndarray:
    """OpenCV CLAHE, clip limit 2.0, 8x8 tiles, on the L channel of Lab; a and b are untouched."""
    _check(img)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILES).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def unsharp(img: np.ndarray) -> np.ndarray:
    """Unsharp mask: img + AMOUNT * (img - gaussian_blur(img, SIGMA)), saturated to uint8."""
    _check(img)
    blur = cv2.GaussianBlur(img, (0, 0), SIGMA)
    return cv2.addWeighted(img, 1 + AMOUNT, blur, -AMOUNT, 0)


def apply(img: np.ndarray, variant: str) -> np.ndarray:
    """One of VARIANTS; "none" returns the input unchanged (the control)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    _check(img)
    if variant in ("clahe", "both"):
        img = clahe(img)
    if variant in ("sharpen", "both"):
        img = unsharp(img)
    return img


def _order(pts: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left (image axes). Fails for plates tilted near 45 degrees or more."""
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return pts[[s.argmin(), d.argmin(), s.argmax(), d.argmax()]]


def perspective_crop(img: np.ndarray, poly: list[tuple[float, float]], fallback: np.ndarray) -> tuple[np.ndarray, str]:
    """Warp the 4 polygon corners (full-image pixel coordinates) to an upright rectangle; no resizing.

    Width = longer of the top and bottom edges, height = longer of the left and right edges, each rounded (at least 1 px).
    Returns (crop, reason), reason one of "warped", "not_4_points" (the 5- and 6-point plates) or "degenerate" (a 4-point polygon
    with an edge under 1 px or an area under 1 px2). In the last two cases `fallback` (the caller's ordinary crop) is returned
    unchanged and the caller counts the reasons. Raises ValueError for a bad image or non-finite points.
    """
    _check(img)
    if len(poly) != 4:
        return fallback, "not_4_points"
    pts = np.asarray(poly, dtype=np.float64)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("bad polygon points")
    tl, tr, br, bl = q = _order(pts)
    edges = [np.linalg.norm(a - b) for a, b in ((tl, tr), (bl, br), (tl, bl), (tr, br))]
    area = 0.5 * abs(sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4)))
    if min(edges) < 1 or area < 1:
        return fallback, "degenerate"
    w, h = max(round(max(edges[:2])), 1), max(round(max(edges[2:])), 1)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), "warped"
