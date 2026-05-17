"""CLI: launch the FastAPI service.

Usage:
    uv run python scripts/serve.py [--host HOST] [--port PORT] [--reload]
Swagger UI is available at http://HOST:PORT/docs once the engine has warmed up.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import uvicorn


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the lb-id-ocr FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind address (default 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000,
                        help="Bind port (default 8000).")
    parser.add_argument("--reload", action="store_true",
                        help="Auto-reload on code changes (dev only).")
    parser.add_argument("--gpu", action="store_true",
                        help="Route inference to GPU (requires paddlepaddle-gpu).")
    args = parser.parse_args()
    # Propagate GPU choice to api.py via env var; uvicorn spawns the app in a
    # separate import path so an in-process flag wouldn't reach it.
    if args.gpu:
        os.environ["LB_ID_OCR_GPU"] = "1"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(
        "lb_id_ocr.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
