"""CLI: run the pipeline over every file in ``samples/`` and print a report.

Usage:
    uv run python scripts/process_batch.py [--samples-dir DIR] [--gpu]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Force UTF-8 stdout — Windows defaults to cp1252 and crashes on Arabic text.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lb_id_ocr.pipeline import process_image
from lb_id_ocr.schema import CONFIDENCE_THRESHOLD, REQUIRED_FIELD_NAMES, OcrResult

_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png"}


def _status_cell(result: OcrResult, field_name: str) -> str:
    fv = getattr(result.fields, field_name)
    if fv is None:
        return "X"
    if fv.confidence < CONFIDENCE_THRESHOLD:
        return "~"
    return "OK"


def _per_file_report(name: str, result: OcrResult) -> None:
    """Pretty-print one sample's detail. Output goes to stdout (it's the user-facing report)."""
    print(f"\n{'=' * 70}")
    print(f"FILE: {name}")
    print(f"  status={result.status}  review_required={result.review_required}  "
          f"time={result.processing_time_ms}ms  raw_lines={len(result.raw_ocr_lines)}")
    print("  First 10 OCR lines:")
    for i, line in enumerate(result.raw_ocr_lines[:10]):
        print(f"    [{i:2d}] conf={line.confidence:.2f}  {line.text!r}")

    print("  Extracted JSON:")
    payload = json.loads(result.model_dump_json())
    payload.pop("raw_ocr_lines", None)  # already shown above
    for line in json.dumps(payload, indent=2, ensure_ascii=False).splitlines():
        print(f"    {line}")

    print("  Per-field status:")
    for field_name in REQUIRED_FIELD_NAMES:
        cell = _status_cell(result, field_name)
        fv = getattr(result.fields, field_name)
        value = fv.value if fv else "<missing>"
        conf = f"{fv.confidence:.2f}" if fv else " -- "
        print(f"    {cell:>2}  {field_name:<22} conf={conf}  value={value!r}")


def _summary_table(rows: list[tuple[str, OcrResult]]) -> None:
    """Print a markdown-style summary table: filename x field."""
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print("=" * 70)
    short_names = {
        "first_name_ar": "first",
        "family_name_ar": "family",
        "father_name_ar": "father",
        "mother_full_name_ar": "mother",
        "dob": "dob",
        "place_of_birth_ar": "place",
        "id_number": "id",
    }
    header = ["file".ljust(38)] + [short_names[f].rjust(7) for f in REQUIRED_FIELD_NAMES]
    print(" | ".join(header))
    print("-+-".join("-" * len(h) for h in header))
    for name, result in rows:
        cells = [name[:38].ljust(38)] + [
            _status_cell(result, f).rjust(7) for f in REQUIRED_FIELD_NAMES
        ]
        print(" | ".join(cells))
    print("\nLegend: OK = confident, ~ = low confidence (<0.85), X = missing")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-OCR Lebanese IDs in samples/.")
    parser.add_argument("--samples-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent / "samples")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    files = sorted(
        p for p in args.samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _SUFFIXES
    )
    if not files:
        print(f"No samples found in {args.samples_dir}")
        return 1

    rows: list[tuple[str, OcrResult]] = []
    for path in files:
        try:
            result = process_image(path, use_gpu=args.gpu)
        except Exception as exc:  # noqa: BLE001 — batch script: report and continue
            logging.exception("Failed on %s: %s", path.name, exc)
            continue
        _per_file_report(path.name, result)
        rows.append((path.name, result))

    _summary_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
