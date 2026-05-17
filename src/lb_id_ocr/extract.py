"""Field extraction from a list of OCR'd text lines.

The new Lebanese ID front has each labeled field on its own line in the form:

    <arabic_label> : <value>

Labels appear at the *start* of the logical-order string (which renders on the
right visually because Arabic is RTL). Splitting on a colon variant therefore
works regardless of visual order.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable

from .normalize import arabic_to_western_digits, clean_arabic_text
from .ocr import OcrLine
from .schema import FieldValue

logger = logging.getLogger(__name__)

ANCHORS: dict[str, list[str]] = {
    "first_name_ar":       ["الاسم"],
    "family_name_ar":      ["الشهرة"],
    "father_name_ar":      ["اسم الاب", "اسم الأب"],
    # Mother label is "اسم الأم وشهرتها" but OCR routinely garbles the
    # "وشهرتها" suffix (e.g. "وشهرغر"); matching only "اسم الام" / "اسم الأم"
    # is reliable and unambiguous (the father anchor uses الأب/الاب, distinct).
    "mother_full_name_ar": ["اسم الام", "اسم الأم"],
    "place_of_birth_ar":   ["محل الولادة"],
    "dob":                 ["تاريخ الولادة"],
}

# Colon variants: ASCII, full-width, Arabic semicolon, Arabic comma.
_COLON_CHARS = (":", "：", "؛", "،")
_COLON_REGEX = re.compile("[" + re.escape("".join(_COLON_CHARS)) + "]")

# Diacritics: tashkil U+064B..U+065F and dagger-alef U+0670, plus tatweel U+0640.
_DIACRITICS_REGEX = re.compile("[ً-ٰٟـ]")

# 9-12 digit run for the ID number; either Arabic-Indic or Western digits.
# Lookbehind/lookahead enforce an exact run length — a 13-digit blob is rejected,
# not silently truncated to 12.
_ID_NUMBER_REGEX = re.compile(r"(?<![٠-٩۰-۹0-9])[٠-٩۰-۹0-9]{9,12}(?![٠-٩۰-۹0-9])")


def _normalize_for_match(s: str) -> str:
    """Strip diacritics and collapse whitespace, for label matching only."""
    s = _DIACRITICS_REGEX.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def _split_on_colon(text: str) -> tuple[str, str] | None:
    """Return ``(left, right)`` of the *first* colon-variant in *text*, or ``None``."""
    match = _COLON_REGEX.search(text)
    if match is None:
        return None
    return text[: match.start()], text[match.end() :]


def _find_anchor_line(
    lines: Iterable[OcrLine], anchors: list[str]
) -> tuple[OcrLine, str] | None:
    """Find the OCR line whose normalized text contains any of *anchors*.

    Returns ``(line, matched_anchor)`` for the first hit, else ``None``.
    """
    norm_anchors = [_normalize_for_match(a) for a in anchors]
    for line in lines:
        norm_text = _normalize_for_match(line.text)
        for anchor in norm_anchors:
            if anchor and anchor in norm_text:
                return line, anchor
    return None


def extract_text_fields(lines: list[OcrLine]) -> dict[str, FieldValue]:
    """For each Arabic-anchored label, locate the line and pull the value after the colon.

    The line's recognition confidence is used as the field's confidence — the
    PaddleOCR result is per-line, not per-token, so there's no finer signal.
    """
    out: dict[str, FieldValue] = {}
    for field_name, anchors in ANCHORS.items():
        hit = _find_anchor_line(lines, anchors)
        if hit is None:
            continue
        line, _ = hit
        parts = _split_on_colon(line.text)
        if parts is None:
            # No colon detected — fall back to dropping the anchor prefix.
            value = _drop_anchor_prefix(line.text, anchors)
        else:
            value = parts[1]
        value = clean_arabic_text(value)
        if not value:
            continue
        out[field_name] = FieldValue(value=value, confidence=line.confidence)
    return out


def _drop_anchor_prefix(text: str, anchors: list[str]) -> str:
    """Remove the first occurrence of any anchor from *text* (best-effort)."""
    norm_text = _normalize_for_match(text)
    for anchor in anchors:
        norm_anchor = _normalize_for_match(anchor)
        idx = norm_text.find(norm_anchor)
        if idx >= 0:
            # We cannot map normalized indices back perfectly; just strip from the
            # raw text using a substring search on raw anchor first, else drop the
            # whole text up to the same length as the anchor.
            raw_idx = text.find(anchor)
            if raw_idx >= 0:
                return text[raw_idx + len(anchor) :]
            return text[len(anchor) :]
    return text


def extract_id_number(
    lines: list[OcrLine], img_height: int, *, lower_fraction: float = 0.55
) -> FieldValue | None:
    """Find a 9-12 digit ID number in the lower portion of the card.

    Only lines whose ``y_center`` falls below ``lower_fraction * img_height``
    are considered; this avoids matching dates or other digit runs near the top.
    Picks the longest digit run across candidate lines.
    """
    threshold_y = img_height * lower_fraction
    best: tuple[str, float] | None = None  # (digits, confidence)
    for line in lines:
        if line.y_center < threshold_y:
            continue
        for match in _ID_NUMBER_REGEX.finditer(line.text):
            digits = arabic_to_western_digits(match.group(0))
            if best is None or len(digits) > len(best[0]):
                best = (digits, line.confidence)
    if best is None:
        return None
    return FieldValue(value=best[0], confidence=best[1])
