"""Pydantic models for the pipeline's JSON output contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["ok", "review_needed", "rejected"]


class FieldValue(BaseModel):
    """A single extracted field: the value plus the recognizer's confidence."""

    model_config = ConfigDict(extra="forbid")

    value: str
    confidence: float = Field(ge=0.0, le=1.0)


class Fields(BaseModel):
    """All structured fields the pipeline tries to extract from the front of the ID.

    Every field is optional: missing fields are represented as ``None`` and
    contribute to ``review_required`` in :class:`OcrResult`.
    """

    model_config = ConfigDict(extra="forbid")

    first_name_ar: FieldValue | None = None
    family_name_ar: FieldValue | None = None
    father_name_ar: FieldValue | None = None
    mother_full_name_ar: FieldValue | None = None
    dob: FieldValue | None = None
    place_of_birth_ar: FieldValue | None = None
    id_number: FieldValue | None = None


class RawOcrLine(BaseModel):
    """One detected text line as returned by the OCR engine."""

    model_config = ConfigDict(extra="forbid")

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[list[float]]


class OcrResult(BaseModel):
    """Top-level result returned by :func:`lb_id_ocr.pipeline.process_image`."""

    model_config = ConfigDict(extra="forbid")

    status: Status
    doc_type: str = "lb_id_new_front"
    fields: Fields
    flags: list[str] = Field(default_factory=list)
    review_required: bool
    processing_time_ms: int
    raw_ocr_lines: list[RawOcrLine] = Field(default_factory=list)


REQUIRED_FIELD_NAMES: tuple[str, ...] = (
    "first_name_ar",
    "family_name_ar",
    "father_name_ar",
    "mother_full_name_ar",
    "dob",
    "place_of_birth_ar",
    "id_number",
)
"""Field names considered required for KYC. Used by the pipeline to compute review state."""

CONFIDENCE_THRESHOLD: float = 0.85
"""Below this, a field gets a ``low_confidence:<field>`` flag and triggers review."""
