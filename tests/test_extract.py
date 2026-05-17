"""Tests for lb_id_ocr.extract."""

from __future__ import annotations

from lb_id_ocr.extract import extract_id_number, extract_text_fields
from lb_id_ocr.ocr import OcrLine


def _line(text: str, *, y: float = 100.0, conf: float = 0.95) -> OcrLine:
    """Build a minimal OcrLine with a stub bbox at the given y_center."""
    bbox = [[0.0, y - 10], [100.0, y - 10], [100.0, y + 10], [0.0, y + 10]]
    return OcrLine(text=text, bbox=bbox, confidence=conf, y_center=y)


class TestExtractTextFields:
    def test_all_anchors_present(self) -> None:
        lines = [
            _line("الاسم : محمد", conf=0.97),
            _line("الشهرة : الحسن", conf=0.96),
            _line("اسم الاب : علي", conf=0.95),
            _line("اسم الام وشهرتها : فاطمة الزهراء", conf=0.92),
            _line("محل الولادة : بيروت", conf=0.90),
            _line("تاريخ الولادة : ١٩٩٠/٠٥/١٦", conf=0.99),
        ]
        out = extract_text_fields(lines)
        assert out["first_name_ar"].value == "محمد"
        assert out["family_name_ar"].value == "الحسن"
        assert out["father_name_ar"].value == "علي"
        assert out["mother_full_name_ar"].value == "فاطمة الزهراء"
        assert out["place_of_birth_ar"].value == "بيروت"
        assert out["dob"].value == "١٩٩٠/٠٥/١٦"
        assert out["first_name_ar"].confidence == 0.97

    def test_arabic_colon_variant(self) -> None:
        lines = [_line("الاسم ؛ محمد")]
        out = extract_text_fields(lines)
        assert out["first_name_ar"].value == "محمد"

    def test_fullwidth_colon(self) -> None:
        lines = [_line("الاسم ：محمد")]
        out = extract_text_fields(lines)
        assert out["first_name_ar"].value == "محمد"

    def test_father_with_hamza_variant(self) -> None:
        # OCR may emit either "اسم الاب" or "اسم الأب"; both should match.
        lines = [_line("اسم الأب : كريم")]
        out = extract_text_fields(lines)
        assert out["father_name_ar"].value == "كريم"

    def test_mother_anchor_matches_with_garbled_suffix(self) -> None:
        # Real OCR output: "وشهرتها" mangled to "وشهرغر"; relaxed anchor
        # ("اسم الام") should still match and extract the trailing text.
        lines = [_line("اسم الام وشهرغر الوري")]
        out = extract_text_fields(lines)
        assert "mother_full_name_ar" in out
        assert "الوري" in out["mother_full_name_ar"].value

    def test_father_anchor_does_not_match_mother_line(self) -> None:
        lines = [_line("اسم الام : فاطمة")]
        out = extract_text_fields(lines)
        assert "father_name_ar" not in out
        assert out["mother_full_name_ar"].value == "فاطمة"

    def test_missing_label_skipped(self) -> None:
        lines = [_line("الاسم : محمد")]
        out = extract_text_fields(lines)
        assert "family_name_ar" not in out

    def test_empty_value_skipped(self) -> None:
        lines = [_line("الاسم :   ")]
        out = extract_text_fields(lines)
        assert "first_name_ar" not in out


class TestExtractIdNumber:
    IMG_H = 1000

    def test_finds_id_in_lower_half(self) -> None:
        lines = [
            _line("noise", y=200),
            _line("١٢٣٤٥٦٧٨٩٠١٢", y=900, conf=0.99),  # 12 Arabic-Indic digits
        ]
        fv = extract_id_number(lines, img_height=self.IMG_H)
        assert fv is not None
        assert fv.value == "123456789012"
        assert fv.confidence == 0.99

    def test_ignores_digit_run_in_upper_half(self) -> None:
        lines = [_line("١٢٣٤٥٦٧٨٩٠١٢", y=100)]
        fv = extract_id_number(lines, img_height=self.IMG_H)
        assert fv is None

    def test_picks_longest_run(self) -> None:
        # Strict-boundary regex: a 13-digit blob produces no match (not truncated).
        lines = [
            _line("١٢٣٤٥٦٧٨٩", y=900, conf=0.90),         # 9 digits
            _line("١٢٣٤٥٦٧٨٩٠١٢٣", y=950, conf=0.85),     # 13 digits — rejected
            _line("١٢٣٤٥٦٧٨٩٠١", y=920, conf=0.88),       # 11 digits — wins
        ]
        fv = extract_id_number(lines, img_height=self.IMG_H)
        assert fv is not None
        assert fv.value == "12345678901"

    def test_western_digits_also_accepted(self) -> None:
        lines = [_line("123456789012", y=900, conf=0.97)]  # 12 Western digits
        fv = extract_id_number(lines, img_height=self.IMG_H)
        assert fv is not None
        assert fv.value == "123456789012"

    def test_no_id_returns_none(self) -> None:
        lines = [_line("just some text", y=900)]
        fv = extract_id_number(lines, img_height=self.IMG_H)
        assert fv is None
