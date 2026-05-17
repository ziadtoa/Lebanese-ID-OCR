"""Thin wrapper around PaddleOCR 3.x (PP-OCRv5, Arabic).

The PaddleOCR model is expensive to load (~100-200 MB on first run, several
seconds even on subsequent loads), so the engine is cached at module scope and
reused across calls.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _register_cudnn_dll_path() -> None:
    """Make cuDNN DLLs discoverable to paddle when running in GPU mode on Windows.

    cuDNN 8.9 ships in the venv at .venv/Lib/site-packages/nvidia/cudnn/bin/ once
    installed via the helper script (see CUDNN_SETUP.md). On Windows we need to
    register that directory explicitly via os.add_dll_directory — adding it to
    PATH is no longer enough since Python 3.8. No-op on non-Windows or when the
    directory doesn't exist (CPU build).
    """
    if sys.platform != "win32":
        return
    candidate = (
        Path(__file__).resolve().parent.parent.parent
        / ".venv" / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin"
    )
    if candidate.is_dir() and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(candidate))


_register_cudnn_dll_path()

logger = logging.getLogger(__name__)

# OCR quality is judged by how many lines came back with rec confidence at or
# above this threshold. Tuned from observation: clean ID-card pages produce
# ~10 such lines; rotation-corrupted pages produce 0-2.
_GOOD_LINE_CONFIDENCE = 0.7
_MIN_GOOD_LINES = 4


@dataclass
class OcrLine:
    """One recognized text line with its quadrilateral bounding box.

    ``bbox`` is a 4-point polygon ``[[x, y], [x, y], [x, y], [x, y]]`` in image
    pixel coordinates (clockwise from top-left in the line's local frame).
    ``y_center`` is the mean y-coordinate of the quad, precomputed for cheap
    spatial filtering downstream.
    """

    text: str
    bbox: list[list[float]]
    confidence: float
    y_center: float = field(default=0.0)


class OcrEngine:
    """PaddleOCR PP-OCRv5 wrapper configured for Arabic ID cards."""

    def __init__(self, *, use_gpu: bool = False, lang: str = "ar") -> None:
        """Initialize the underlying ``PaddleOCR`` instance.

        Args:
            use_gpu: When ``True`` use ``device="gpu:0"``; otherwise CPU.
            lang: PaddleOCR language code (default ``"ar"`` for Arabic).
        """
        from paddleocr import PaddleOCR  # imported lazily — heavy import

        device = "gpu:0" if use_gpu else "cpu"
        logger.info("Loading PaddleOCR PP-OCRv5 (lang=%s, device=%s)", lang, device)
        # enable_mkldnn=False: paddlepaddle 3.3 has a PIR + oneDNN backend bug on
        # Windows that crashes inference with "ConvertPirAttribute2RuntimeAttribute
        # not support [pir::ArrayAttribute<...>]". Disabling oneDNN forces the
        # standard CPU kernels and avoids the crash. A small perf hit; correctness wins.
        #
        # NOTE on detector: PP-OCRv5_mobile_det was tried as a speedup. On these ID
        # cards it dropped recognition quality so much that the rotation-fallback
        # heuristic flagged every page as bad. Sticking with the default server
        # detector — correctness > the 2-3s latency budget for the MVP.
        self._ocr = PaddleOCR(
            lang=lang,
            device=device,
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            enable_mkldnn=False,
        )
        logger.info("PaddleOCR loaded.")

    def run_with_orientation_fallback(
        self, img: np.ndarray,
    ) -> tuple[list[OcrLine], np.ndarray]:
        """Run OCR; if the result looks poor, retry at 90°/180°/270° and pick the best.

        Quality is measured by the number of recognized lines with confidence
        above :data:`_GOOD_LINE_CONFIDENCE`. The built-in document orientation
        classifier handles most cards, so the fallback only fires when it
        clearly failed — e.g. ~90° rotated PDFs where the classifier guessed
        wrong and the recognizer produced garbled Arabic.

        Returns the chosen lines AND the corresponding (possibly rotated) image,
        so downstream spatial filtering (e.g. lower-half ID number search) uses
        the same coordinate frame as the bboxes.
        """
        best_lines = self.run(img)
        best_img = img
        best_score = _quality_score(best_lines)
        if best_score >= _MIN_GOOD_LINES:
            return best_lines, best_img
        logger.info(
            "Initial OCR quality low (good_lines=%d/%d); trying 90/180/270 rotations",
            best_score, len(best_lines),
        )
        for rot_code, label in (
            (cv2.ROTATE_90_CLOCKWISE, "90"),
            (cv2.ROTATE_180, "180"),
            (cv2.ROTATE_90_COUNTERCLOCKWISE, "270"),
        ):
            rotated = cv2.rotate(img, rot_code)
            lines = self.run(rotated)
            score = _quality_score(lines)
            logger.info("Rotation %s deg quality=%d/%d", label, score, len(lines))
            if score > best_score:
                best_score, best_lines, best_img = score, lines, rotated
        return best_lines, best_img

    def run(self, img: np.ndarray) -> list[OcrLine]:
        """Run OCR on a BGR ``numpy`` image and return one :class:`OcrLine` per text line.

        The PaddleOCR 3.x ``OCRResult`` is a ``dict`` subclass — fields are read
        via ``result["rec_texts"]``, not as attributes. Using ``getattr`` returns
        ``None`` silently and would yield zero lines for every image.
        """
        results: list[Any] = self._ocr.predict(img)
        if not results:
            return []
        res = results[0]
        texts = list(res.get("rec_texts") or [])
        scores = list(res.get("rec_scores") or [])
        polys = list(res.get("rec_polys") or [])

        lines: list[OcrLine] = []
        for text, score, poly in zip(texts, scores, polys):
            poly_list = _poly_to_list(poly)
            y_center = float(np.mean([pt[1] for pt in poly_list])) if poly_list else 0.0
            lines.append(
                OcrLine(
                    text=_fix_gpu_mojibake(str(text)),
                    bbox=poly_list,
                    confidence=float(score),
                    y_center=y_center,
                )
            )
        return lines


def _quality_score(lines: list[OcrLine]) -> int:
    """Count of recognized lines with confidence at or above ``_GOOD_LINE_CONFIDENCE``."""
    return sum(1 for line in lines if line.confidence >= _GOOD_LINE_CONFIDENCE)


# PaddleOCR's Arabic recognizer on the GPU (paddle 3.3.1 cu118 + cuDNN 8.9)
# emits the Arabic-Indic zero ٠ (U+0660) as U+FFFD + U+00A0 (replacement char
# + NBSP). The CPU build produces ٠ correctly with the same model weights —
# this looks like a non-deterministic cuDNN softmax behaviour on the rec head.
# We patch it at the recognition boundary so downstream digit normalization
# and field regexes see the right character. Only the zero case is mapped:
# other corruption patterns (e.g. �­ for ح) are rare and stay as
# replacement chars so they surface in raw_ocr_lines for debugging.
_GPU_MOJIBAKE_MAP = (
    ("� ", "٠"),
)


def _fix_gpu_mojibake(text: str) -> str:
    """Substitute known GPU-recognizer mojibake sequences with their real characters."""
    for bad, good in _GPU_MOJIBAKE_MAP:
        if bad in text:
            text = text.replace(bad, good)
    return text


def _poly_to_list(poly: Any) -> list[list[float]]:
    """Normalize a polygon (ndarray or nested list) to ``list[list[float]]``."""
    if poly is None:
        return []
    if isinstance(poly, np.ndarray):
        return [[float(x), float(y)] for x, y in poly.tolist()]
    return [[float(pt[0]), float(pt[1])] for pt in poly]


_engine_cache: dict[tuple[bool, str], OcrEngine] = {}


def get_engine(*, use_gpu: bool = False, lang: str = "ar") -> OcrEngine:
    """Return a cached :class:`OcrEngine`, instantiating on first call.

    Caching is keyed on ``(use_gpu, lang)`` so batch scripts avoid the
    multi-second model-load cost on every image.
    """
    key = (use_gpu, lang)
    if key not in _engine_cache:
        _engine_cache[key] = OcrEngine(use_gpu=use_gpu, lang=lang)
    return _engine_cache[key]
