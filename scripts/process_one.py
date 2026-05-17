"""CLI: process a single image or PDF and print the JSON result.

Usage:
    uv run python scripts/process_one.py <path> [--gpu] [--output OUT.json]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Force UTF-8 stdout — Windows defaults to cp1252 and crashes on Arabic text.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Allow running from a fresh checkout without `uv pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lb_id_ocr.pipeline import process_image


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR a Lebanese ID front (new format).")
    parser.add_argument("path", type=Path, help="Path to JPG/PNG/PDF.")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (default: CPU).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Write JSON to this file instead of stdout.")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG logging.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    result = process_image(args.path, use_gpu=args.gpu)
    payload = result.model_dump_json(indent=2)
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
