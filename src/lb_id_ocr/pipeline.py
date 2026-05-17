"""End-to-end pipeline: image path in, :class:`OcrResult` out."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .extract import extract_id_number, extract_text_fields
from .normalize import (
    arabic_to_western_digits,
    clean_arabic_text,
    clean_mother_name,
    parse_dob,
)
from .ocr import get_engine
from .preprocess import load_image
from .schema import (
    CONFIDENCE_THRESHOLD,
    REQUIRED_FIELD_NAMES,
    FieldValue,
    Fields,
    OcrResult,
    RawOcrLine,
)

logger = logging.getLogger(__name__)


def process_image(path: str | Path, *, use_gpu: bool = False) -> OcrResult:
    """Run the full pipeline on a single image or PDF and return the structured result."""
    t0 = time.perf_counter()

    img = load_image(path)
    # Note: the OpenCV minAreaRect deskew step was removed — on small images it
    # occasionally rotated the page into an orientation Paddle could not recover
    # from, triggering the 4-rotation fallback unnecessarily (e.g. the small JPG
    # of sample 1 went from 1 OCR pass to 4, ~7s -> ~31s). Paddle's built-in
    # doc orientation classifier + the fallback already handle big rotations;
    # sub-degree tilt is something PP-OCRv5's recognizer is robust to.

    engine = get_engine(use_gpu=use_gpu)
    # Use the fallback path: it returns the (possibly rotated) image whose
    # coordinate frame matches the OCR bboxes, so id-number lower-half
    # filtering downstream uses consistent y-coordinates.
    lines, img = engine.run_with_orientation_fallback(img)
    logger.info("OCR produced %d lines", len(lines))

    text_fields = extract_text_fields(lines)
    id_field = extract_id_number(lines, img_height=img.shape[0])
    if id_field is not None:
        text_fields["id_number"] = id_field

    if "dob" in text_fields:
        raw_dob = text_fields["dob"]
        iso = parse_dob(raw_dob.value)
        if iso is not None:
            text_fields["dob"] = FieldValue(value=iso, confidence=raw_dob.confidence)
        else:
            # Keep raw value but flag downstream that parsing failed.
            text_fields["dob"] = FieldValue(
                value=arabic_to_western_digits(raw_dob.value),
                confidence=raw_dob.confidence,
            )

    for name in ("first_name_ar", "family_name_ar", "father_name_ar",
                 "place_of_birth_ar"):
        if name in text_fields:
            fv = text_fields[name]
            text_fields[name] = FieldValue(
                value=clean_arabic_text(fv.value), confidence=fv.confidence,
            )
    if "mother_full_name_ar" in text_fields:
        fv = text_fields["mother_full_name_ar"]
        text_fields["mother_full_name_ar"] = FieldValue(
            value=clean_mother_name(fv.value), confidence=fv.confidence,
        )

    fields = Fields(**text_fields)

    flags: list[str] = []
    review_required = False
    extracted_any = False
    for name in REQUIRED_FIELD_NAMES:
        fv = getattr(fields, name)
        if fv is None:
            flags.append(f"missing:{name}")
            review_required = True
            continue
        extracted_any = True
        if fv.confidence < CONFIDENCE_THRESHOLD:
            flags.append(f"low_confidence:{name}")
            review_required = True

    if not extracted_any:
        status = "rejected"
    elif review_required:
        status = "review_needed"
    else:
        status = "ok"

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    raw = [
        RawOcrLine(text=line.text, confidence=line.confidence, bbox=line.bbox)
        for line in lines
    ]
    return OcrResult(
        status=status,
        fields=fields,
        flags=flags,
        review_required=review_required,
        processing_time_ms=elapsed_ms,
        raw_ocr_lines=raw,
    )
