"""Time the pipeline on the same ID rendered as JPG vs as PDF.

Usage:
    uv run python scripts/bench_jpg_vs_pdf.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lb_id_ocr.ocr import get_engine
from lb_id_ocr.pipeline import process_image

ROOT = Path(__file__).resolve().parent.parent
PAIRS = [
    ("JPG", ROOT / "samples" / "1_0001_page-0001.jpg"),
    ("PDF", ROOT / "samples" / "1_0001.pdf"),
]


def main() -> int:
    print("Warming engine...")
    get_engine()
    print("Engine ready.\n")

    for label, path in PAIRS:
        # Two runs each to surface variance and let any per-image first-pass
        # caching settle. Both runs share the same warm OCR engine.
        for run_idx in (1, 2):
            t0 = time.perf_counter()
            result = process_image(path)
            elapsed = (time.perf_counter() - t0) * 1000
            fields_extracted = sum(
                1 for f in (
                    result.fields.first_name_ar, result.fields.family_name_ar,
                    result.fields.father_name_ar, result.fields.mother_full_name_ar,
                    result.fields.dob, result.fields.place_of_birth_ar,
                    result.fields.id_number,
                ) if f is not None
            )
            print(
                f"  {label} run {run_idx}: {elapsed:>8.1f} ms "
                f"({fields_extracted}/7 fields, status={result.status})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
