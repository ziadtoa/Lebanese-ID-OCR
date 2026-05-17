# lb-id-ocr

OCR service for the front side of modern (post-2016) **Lebanese national ID
cards**. Extracts the seven structured fields, returns JSON, runs entirely
on-premise. Designed as the OCR backend for a telecom KYC system.

| | |
|---|---|
| Document type | New Lebanese ID (post-2016), front side |
| Fields | first / family / father / mother / DOB / place / ID number |
| Input | JPG, PNG, PDF |
| Output | JSON with per-field confidence + `review_required` flag |
| Runtime | CPU (~10 s/card) or NVIDIA GPU (~0.4 s/card) |
| Dependencies | PaddleOCR PP-OCRv5, FastAPI, PyMuPDF, OpenCV |

For deeper detail:
- **[DEPLOYMENT.md](DEPLOYMENT.md)** — install, ops, GPU setup, troubleshooting
- **[BUSINESS_AND_TECHNICAL.md](BUSINESS_AND_TECHNICAL.md)** — what it does, why these choices, accuracy & perf numbers
- **[CUDNN_SETUP.md](CUDNN_SETUP.md)** — standalone cuDNN install guide

---

## Quick start

Prereqs: **Python 3.10** and **uv** (https://docs.astral.sh/uv).

```powershell
git clone <repo-url> lebanese-id-ocr
cd lebanese-id-ocr
uv sync
```

`uv sync` installs everything including the PaddlePaddle CPU wheel (~400 MB
from Baidu's index, ~2-5 min).

Try it:

```powershell
uv run python scripts/process_one.py samples/1_0001.pdf
```

First run downloads ~150 MB of PaddleOCR model weights to
`%USERPROFILE%\.paddlex\official_models\` and takes ~30 s. Subsequent
calls reuse the cache.

---

## Usage

### 1. CLI — single file

```powershell
uv run python scripts/process_one.py <path>                    # JPG/PNG/PDF -> JSON on stdout
uv run python scripts/process_one.py <path> --output out.json  # write to file
uv run python scripts/process_one.py <path> --gpu              # GPU mode (see below)
uv run python scripts/process_one.py <path> --verbose          # DEBUG logging
```

### 2. CLI — batch over a directory

```powershell
uv run python scripts/process_batch.py                              # default: samples/
uv run python scripts/process_batch.py --samples-dir path/to/dir
uv run python scripts/process_batch.py --gpu
```

Prints per-file detail (raw OCR lines + extracted JSON + ✓/~/✗ field status)
and a summary table at the end.

### 3. HTTP API (FastAPI)

```powershell
uv run python scripts/serve.py                                       # http://127.0.0.1:8000
uv run python scripts/serve.py --host 0.0.0.0 --port 8080
uv run python scripts/serve.py --gpu                                 # GPU mode
```

Endpoints:
- `POST /ocr` — multipart upload, returns `OcrResult` JSON
- `GET /health` — liveness probe
- `GET /docs` — interactive Swagger UI
- `GET /redoc` — alternative API browser
- `GET /openapi.json` — full OpenAPI 3.1 spec

Example:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ocr" -F "file=@samples/1_0001.pdf"
```

Or just open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) and use the **Try it out** button.

---

## Output schema

```json
{
  "status": "ok",
  "doc_type": "lb_id_new_front",
  "fields": {
    "first_name_ar":       { "value": "<first name>",       "confidence": 0.95 },
    "family_name_ar":      { "value": "<family name>",      "confidence": 0.94 },
    "father_name_ar":      { "value": "<father name>",      "confidence": 0.93 },
    "mother_full_name_ar": { "value": "<mother full name>", "confidence": 0.94 },
    "dob":                 { "value": "YYYY-MM-DD",         "confidence": 0.90 },
    "place_of_birth_ar":   { "value": "<place of birth>",   "confidence": 0.94 },
    "id_number":           { "value": "<12-digit id>",      "confidence": 0.96 }
  },
  "flags": [],
  "review_required": false,
  "processing_time_ms": 412,
  "raw_ocr_lines": [ ... ]
}
```

- `status`: `ok` | `review_needed` | `rejected`
- `review_required`: true if any required field is missing OR has
  confidence below 0.85
- Field values may be `null` if extraction failed
- Full Pydantic schema in [`src/lb_id_ocr/schema.py`](src/lb_id_ocr/schema.py)

---

## GPU mode (optional, ~25× faster)

Required for the 2-3 s/card SLA. Three extra steps:

1. **Swap the paddle wheel** in `pyproject.toml` (CPU → GPU; index `cpu/` → `cu118/`)
   then `uv sync`.
2. **Install cuDNN 8.9** and **cuBLAS 11** (Windows DLLs from NVIDIA's open
   redist — see [CUDNN_SETUP.md](CUDNN_SETUP.md) for direct URLs).
3. **Run with `--gpu`** on any script.

Full walkthrough in [DEPLOYMENT.md §3](DEPLOYMENT.md#3-install-gpu-mode--recommended-for-production).

---

## Tests

```powershell
uv run pytest -q
```

40 unit tests covering normalization (digits, dates, Arabic cleanup,
mother-name suffix stripping) and field extraction (anchor matching, RTL
ordering, ID-number lower-half filtering, hamza variants). Tests do not hit
PaddleOCR — they run in milliseconds.

---

## Repository layout

```
.
├── README.md                       # this file
├── DEPLOYMENT.md                   # ops / install / troubleshooting
├── BUSINESS_AND_TECHNICAL.md       # what & why
├── CUDNN_SETUP.md                  # GPU dependency install
├── pyproject.toml                  # deps, indexes (CPU vs GPU swap point)
├── samples/                        # test cards (JPG + PDF)
├── src/lb_id_ocr/
│   ├── schema.py                   # pydantic output models
│   ├── normalize.py                # digits / dates / Arabic cleanup
│   ├── ocr.py                      # PaddleOCR wrapper + rotation fallback
│   ├── preprocess.py               # PDF/image loader
│   ├── extract.py                  # anchor-label field extraction
│   ├── pipeline.py                 # orchestrator
│   └── api.py                      # FastAPI app
├── scripts/
│   ├── process_one.py              # single-file CLI
│   ├── process_batch.py            # batch CLI
│   ├── serve.py                    # FastAPI server launcher
│   └── install_cudnn.py            # NVIDIA DLL extractor (GPU mode)
└── tests/
    ├── test_normalize.py
    └── test_extract.py
```

---

## Known limitations (MVP scope)

- Front side only (back side / address not extracted)
- New (post-2016) ID format only
- Hamza on family names is dropped systematically by the OCR
  (e.g., a name spelled with `أ` comes back with `ا`)
- DOB occasionally clipped by the detector on some scans

The system **self-flags every uncertain extraction** (`status=review_needed`)
so no degraded extraction is silently accepted. Full accuracy breakdown in
[BUSINESS_AND_TECHNICAL.md §6](BUSINESS_AND_TECHNICAL.md#6-measured-accuracy).

---

## License

Internal use, telecom KYC project.
