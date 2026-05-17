"""String normalization helpers: digits, dates, Arabic Unicode cleanup.

These are pure functions: no I/O, no logging, no global state.
"""

from __future__ import annotations

import re

_ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_WESTERN_DIGITS = "0123456789"

_DIGIT_TRANSLATION = str.maketrans(
    _ARABIC_INDIC_DIGITS + _PERSIAN_DIGITS,
    _WESTERN_DIGITS + _WESTERN_DIGITS,
)

_TATWEEL = "ـ"

_DOB_PATTERN = re.compile(r"(\d{4})[\/\-.](\d{1,2})[\/\-.](\d{1,2})")

# Fallback for cards where OCR drops the date separators entirely, e.g.
# "تاريخ الولادة،١٩٦٣٠١٢٢" -> "19630122". Anchored on 19xx/20xx and an exact
# 8-digit boundary so it won't catch ID numbers or other digit runs.
_DOB_COMPACT_PATTERN = re.compile(r"(?<!\d)(19|20)(\d{2})(\d{2})(\d{2})(?!\d)")


def arabic_to_western_digits(s: str) -> str:
    """Replace Arabic-Indic and Persian digits in *s* with ASCII ``0-9``.

    Non-digit characters are left untouched.
    """
    return s.translate(_DIGIT_TRANSLATION)


def clean_arabic_text(s: str) -> str:
    """Light cleanup for Arabic text: drop tatweel and collapse whitespace.

    Deliberately does NOT normalize alef variants (أ إ آ ا) or hamza forms —
    those distinctions are legally significant in Lebanese names.
    """
    s = s.replace(_TATWEEL, "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


_MOTHER_LABEL_GARBLES: tuple[str, ...] = (
    # Original label.
    "وشهرتها",
    # Observed OCR variants across the sample set, listed longest-first below
    # via sorting. Order in this tuple is just for readability.
    "وشهرها",
    "وشهرقا",  # most common: samples 1, 3, 4, 5 (clean recognition)
    "وشهرغر",  # sample 1.24.13 (heavy OCR degradation)
    "وشهرق",   # sample 2 and 1_0001.jpg (OCR merged label with first char of name)
    "وشهرغ",
)


def clean_mother_name(s: str) -> str:
    """Strip a leading garbled OCR form of ``وشهرتها`` from a mother-name value.

    The mother label on the card is ``اسم الأم وشهرتها``; the extractor matches
    on the relaxed anchor ``اسم الام``, leaving ``وشهرتها`` glued to the front
    of the value. OCR consistently mangles that word and a fixed-length strip
    fails because the garble length varies (5-7 chars depending on whether the
    recognizer merged it with the following name).

    Matches against a longest-first table of observed OCR variants; on a hit,
    strips exactly that prefix. Falls back to a 6-char strip for unknown
    ``وش...`` variants. Safe because Arabic names starting with ``وش`` are
    vanishingly rare; if the value doesn't start with ``وش`` it is returned
    unchanged.
    """
    s = clean_arabic_text(s)
    if not s.startswith("وش"):
        return s
    for prefix in sorted(_MOTHER_LABEL_GARBLES, key=len, reverse=True):
        if s.startswith(prefix):
            return s[len(prefix):].lstrip()
    # Unknown variant: prefer a whitespace boundary in the first 8 chars; else
    # strip the most common length (6).
    head = s[:8]
    space_idx = head.find(" ")
    if space_idx > 0:
        return s[space_idx:].lstrip()
    return s[6:].lstrip()


def parse_dob(s: str) -> str | None:
    """Parse a date-of-birth string into ISO 8601 (``YYYY-MM-DD``).

    Accepts the card's printed form (``YYYY/MM/DD``) with ``/``, ``-``, or ``.``
    separators, and as a fallback the compact 8-digit ``YYYYMMDD`` form that
    OCR sometimes produces when separators are dropped. Digits may be
    Arabic-Indic, Persian, or Western.
    Returns ``None`` if no plausible date is found or the date is out of range.
    """
    westernized = arabic_to_western_digits(s)
    match = _DOB_PATTERN.search(westernized)
    if match is not None:
        year, month, day = (int(part) for part in match.groups())
    else:
        compact = _DOB_COMPACT_PATTERN.search(westernized)
        if compact is None:
            return None
        century, yy, mm, dd = compact.groups()
        year = int(century + yy)
        month = int(mm)
        day = int(dd)
    if not (1900 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"
