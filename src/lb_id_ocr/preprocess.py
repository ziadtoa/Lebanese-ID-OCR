"""Image loading (JPEG/PNG/PDF) and light deskew.

PDFs are rendered with PyMuPDF (``fitz``) at 300 DPI — no Poppler dependency,
which would be a pain on Windows.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np

logger = logging.getLogger(__name__)

# 200 DPI on both CPU and GPU. Tried 300 DPI on GPU expecting an accuracy
# bump from "free" resolution, but PaddleOCR PP-OCRv5's Arabic recognizer
# regressed at the higher input size — Arabic-Indic zero (U+0660) started
# coming back as a U+FFFD replacement char, breaking DOB and ID extraction
# on files that worked fine at 200 DPI. The recognizer is apparently tuned
# to a specific text-line scale and 200 DPI happens to hit it for ID cards.
_PDF_DPI = 200
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image or the first page of a PDF as a BGR ``numpy`` array.

    Args:
        path: Filesystem path. Suffix dispatch: ``.pdf`` goes through PyMuPDF;
            ``.jpg/.jpeg/.png/.bmp/.webp`` go through OpenCV.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the suffix is unsupported or decoding fails.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        img = _render_pdf_first_page(p, dpi=_PDF_DPI)
    elif suffix in _IMAGE_SUFFIXES:
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"OpenCV failed to decode image: {p}")
    else:
        raise ValueError(f"Unsupported file type {suffix!r}: {p}")
    logger.info("Loaded %s -> shape=%s", p.name, img.shape)
    return img


def _render_pdf_first_page(path: Path, *, dpi: int) -> np.ndarray:
    """Render page 0 of *path* to a BGR ``numpy`` array at the given DPI."""
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(path) as doc:
        if doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {path}")
        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    # PyMuPDF emits RGB; PaddleOCR (and OpenCV downstream) want BGR.
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def deskew(img: np.ndarray, *, max_angle_deg: float = 10.0) -> np.ndarray:
    """Light deskew using ``cv2.minAreaRect`` on a binarized text mask.

    Rotates only if the estimated tilt is between 0.5° and ``max_angle_deg``.
    Large rotations (90/180/270) are PaddleOCR's job via the doc orientation
    classifier.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary > 0))
    if coords.size == 0:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    # minAreaRect's angle is in (-90, 0]; convert to a signed tilt near 0.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5 or abs(angle) > max_angle_deg:
        return img
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    rot = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        img, rot, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    logger.info("Deskew applied: angle=%.2f deg", angle)
    return rotated
