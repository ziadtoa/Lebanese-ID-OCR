"""FastAPI wrapper around the OCR pipeline.

Run with: ``uv run python scripts/serve.py`` (Swagger UI at /docs).
"""

from __future__ import annotations

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, UploadFile

from .ocr import get_engine
from .pipeline import process_image
from .schema import OcrResult

logger = logging.getLogger(__name__)

_ALLOWED_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png"}
# Set by scripts/serve.py via --gpu; lets the server route inference through the
# GPU engine without changing the request payload.
_USE_GPU = os.environ.get("LB_ID_OCR_GPU", "").lower() in ("1", "true", "yes")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Warm up the PaddleOCR engine before serving requests.

    Without this, the first incoming request pays a ~5-10s model-load cost.
    """
    logger.info("Warming up OCR engine on startup (use_gpu=%s)...", _USE_GPU)
    get_engine(use_gpu=_USE_GPU)
    logger.info("OCR engine ready.")
    yield


app = FastAPI(
    title="Lebanese ID OCR",
    description=(
        "MVP OCR service for the front side of post-2016 Lebanese national IDs. "
        "Upload a JPEG, PNG, or PDF; receive structured JSON fields with confidences."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/ocr", response_model=OcrResult, tags=["ocr"])
async def ocr(file: UploadFile = File(..., description="JPEG/PNG/PDF of the ID front")) -> OcrResult:
    """Run OCR on an uploaded ID image or PDF and return the structured fields.

    PaddleOCR and PyMuPDF both prefer disk paths, so the upload is spooled to a
    temp file. The first request may take longer if engine warmup hasn't finished.
    """
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type {suffix!r}. "
                f"Allowed: {sorted(_ALLOWED_SUFFIXES)}"
            ),
        )
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(contents)
        tmp_path = Path(tmp.name)
    try:
        return process_image(tmp_path, use_gpu=_USE_GPU)
    finally:
        try:
            tmp_path.unlink()
        except OSError:
            logger.warning("Could not delete temp file %s", tmp_path)
