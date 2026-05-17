"""Tests for lb_id_ocr.normalize."""

from lb_id_ocr.normalize import (
    arabic_to_western_digits,
    clean_arabic_text,
    clean_mother_name,
    parse_dob,
)


class TestArabicToWesternDigits:
    def test_arabic_indic(self) -> None:
        assert arabic_to_western_digits("٠١٢٣٤٥٦٧٨٩") == "0123456789"

    def test_persian(self) -> None:
        assert arabic_to_western_digits("۰۱۲۳۴۵۶۷۸۹") == "0123456789"

    def test_mixed_with_separators(self) -> None:
        assert arabic_to_western_digits("١٩٩٠/٠٥/١٦") == "1990/05/16"

    def test_leaves_non_digits_alone(self) -> None:
        assert arabic_to_western_digits("hello ٠١٢") == "hello 012"

    def test_empty(self) -> None:
        assert arabic_to_western_digits("") == ""


class TestCleanArabicText:
    def test_strips_tatweel(self) -> None:
        # محـمد -> محمد (tatweel removed)
        assert clean_arabic_text("محـــمد") == "محمد"

    def test_collapses_whitespace(self) -> None:
        assert clean_arabic_text("  محمد   عبد \tالله  ") == "محمد عبد الله"

    def test_preserves_alef_variants(self) -> None:
        # Legally significant: أ إ آ must NOT be normalized to ا.
        assert clean_arabic_text("أحمد") == "أحمد"
        assert clean_arabic_text("إبراهيم") == "إبراهيم"
        assert clean_arabic_text("آدم") == "آدم"


class TestParseDob:
    def test_western_slash(self) -> None:
        assert parse_dob("1990/05/16") == "1990-05-16"

    def test_arabic_indic(self) -> None:
        assert parse_dob("١٩٩٠/٠٥/١٦") == "1990-05-16"

    def test_dash_separator(self) -> None:
        assert parse_dob("1990-05-16") == "1990-05-16"

    def test_single_digit_month_day(self) -> None:
        assert parse_dob("1990/5/6") == "1990-05-06"

    def test_finds_date_in_surrounding_text(self) -> None:
        assert parse_dob("تاريخ الولادة 1985/12/03 something") == "1985-12-03"

    def test_invalid_returns_none(self) -> None:
        assert parse_dob("not a date") is None

    def test_out_of_range_month(self) -> None:
        assert parse_dob("1990/13/01") is None

    def test_out_of_range_year(self) -> None:
        assert parse_dob("1750/05/16") is None

    def test_compact_yyyymmdd(self) -> None:
        # Models OCR output where separators got dropped after the label.
        assert parse_dob("تاريخ الولادة،١٩٩٠٠٥١٥") == "1990-05-15"

    def test_compact_western(self) -> None:
        assert parse_dob("19900515") == "1990-05-15"

    def test_compact_rejects_non_19_or_20_century(self) -> None:
        # 8 digits starting with neither 19 nor 20 must not be parsed as a date.
        assert parse_dob("18500101") is None

    def test_compact_rejects_embedded_in_longer_run(self) -> None:
        # An ID-like 12-digit run must not be misread as a date.
        assert parse_dob("123456789012") is None


class TestCleanMotherName:
    def test_strips_wshrqa_glued(self) -> None:
        # OCR variant where "وشهرقا" is glued directly to the name (no space).
        assert clean_mother_name("وشهرقافاطمة الحسن") == "فاطمة الحسن"

    def test_strips_wshrqa_with_space(self) -> None:
        # Same OCR garble, with the space preserved.
        assert clean_mother_name("وشهرقا فاطمة الحسن") == "فاطمة الحسن"

    def test_strips_wshrq_merged_name(self) -> None:
        # OCR merged the label with the first char of the name AND dropped a
        # char of the name. Strip exactly "وشهرق" so we recover the most we can
        # rather than over-stripping further into the actual name. Here the
        # next char after "وشهرق" is "ب" (not "ا"), so the longer "وشهرقا"
        # garble doesn't match and we correctly fall through to the 5-char one.
        assert clean_mother_name("وشهرقبيلة الحسن") == "بيلة الحسن"

    def test_strips_wshrghr(self) -> None:
        # OCR variant where "وشهرغر" is followed by a space then the name.
        assert clean_mother_name("وشهرغر الحسن") == "الحسن"

    def test_strips_original_label(self) -> None:
        # In the unlikely case OCR returns the literal label, it still strips.
        assert clean_mother_name("وشهرتها فاطمة الزهراء") == "فاطمة الزهراء"

    def test_preserves_clean_name_without_label(self) -> None:
        assert clean_mother_name("فاطمة الزهراء") == "فاطمة الزهراء"

    def test_preserves_real_w_name(self) -> None:
        # Arabic names starting with "و" but not "وش" must NOT be stripped.
        assert clean_mother_name("وفاء سفر") == "وفاء سفر"
