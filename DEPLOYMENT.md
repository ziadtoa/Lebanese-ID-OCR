# Deployment Guide — lb-id-ocr

OCR service for the front side of post-2016 Lebanese national ID cards. Ships
as a Python package with a CLI (batch + single-file) and an HTTP API
(FastAPI + Swagger UI).

---

## 1. Prerequisites

### Hardware

| Mode | Min spec | Typical per-card latency |
|---|---|---|
| CPU only | x86_64, 4 cores, 8 GB RAM | ~10 s (clean PDF), up to ~50 s (rotated) |
| GPU      | NVIDIA RTX 4050 or better, 6+ GB VRAM | ~0.4 s (clean PDF), up to ~1.8 s (rotated) |

CPU mode meets correctness requirements but is **not** under the original
2-3 s/card SLA. GPU mode meets it comfortably.

### Software

- **Windows 10/11 x64** (development & current production target)
- **Python 3.10** (pin enforced in `pyproject.toml`)
- **uv** ≥ 0.11 (`pip install uv` or per https://docs.astral.sh/uv)
- (GPU mode only) **NVIDIA driver ≥ 525**, **CUDA 11.8 redistributable DLLs**
  (cuDNN 8.9, cuBLAS 11) — see step 4 below
- Outbound HTTPS to:
  - `paddlepaddle.org.cn` (paddle wheels)
  - `huggingface.co` (PaddleOCR model weights on first run)
  - `developer.download.nvidia.com` (cuDNN/cuBLAS redist, GPU mode)

---

## 2. Install (CPU mode — default)

```powershell
git clone <repo-url> lebanese-id-ocr
cd lebanese-id-ocr
uv sync
```

`uv sync` does the full env setup: creates `.venv/`, downloads
`paddlepaddle==3.3.0` (CPU build, ~400 MB from Baidu's index), `paddleocr`,
`fastapi`, `pymupdf`, `opencv-python`, and the rest. Takes 1-5 min.

### Verify

```powershell
uv run pytest -q
uv run python scripts/process_one.py samples/1_0001.pdf
```

First `process_one.py` run downloads ~150 MB of PP-OCRv5 model weights to
`%USERPROFILE%\.paddlex\official_models\`. Subsequent runs use the cache.

---

## 3. Install (GPU mode — recommended for production)

Two extra steps on top of CPU install.

### 3a. Swap to the GPU paddle wheel

Edit `pyproject.toml`:

```toml
# was: "paddlepaddle==3.3.0"
"paddlepaddle-gpu==3.3.1",
```

```toml
[[tool.uv.index]]
name = "paddle-gpu"
url = "https://www.paddlepaddle.org.cn/packages/stable/cu118/"
explicit = true

[tool.uv.sources]
paddlepaddle-gpu = { index = "paddle-gpu" }
```

Then `uv sync` (downloads ~730 MB GPU wheel).

### 3b. Install cuDNN + cuBLAS redistributables

The paddle GPU wheel does not bundle these; download manually from NVIDIA's
open redist (no login required):

1. **cuDNN 8.9.7** (670 MB):
   `https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-8.9.7.29_cuda11-archive.zip`

2. **cuBLAS 11.11** (420 MB):
   `https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-11.11.3.6-archive.zip`

Recommend using a browser download manager; `uv`/`pip` can be unreliably
slow on these URLs from outside Asia.

Run the helper script on each downloaded ZIP:

```powershell
uv run python scripts/install_cudnn.py "C:\path\to\cudnn-windows-x86_64-8.9.7.29_cuda11-archive.zip"
uv run python scripts/install_cudnn.py "C:\path\to\libcublas-windows-x86_64-11.11.3.6-archive.zip"
```

The script extracts the relevant DLLs into
`.venv/Lib/site-packages/nvidia/cudnn/bin/`. `src/lb_id_ocr/ocr.py`
registers that directory with `os.add_dll_directory()` at import time, so no
PATH manipulation is needed.

### 3c. Verify GPU

```powershell
uv run python -c "import paddle; print('cuda:', paddle.is_compiled_with_cuda(), 'count:', paddle.device.cuda.device_count())"
```

Expected: `cuda: True count: 1`. If you see a `PreconditionNotMetError: cudnn64_8.dll ... is not configured`, one or more DLLs are missing — re-run the install script on the appropriate ZIP.

---

## 4. Running

### Single file (CLI)

```powershell
uv run python scripts/process_one.py <path>           # CPU
uv run python scripts/process_one.py <path> --gpu     # GPU
uv run python scripts/process_one.py <path> --output result.json
```

Accepts `.pdf`, `.jpg`, `.jpeg`, `.png`. Prints (or writes) the structured JSON
result. See `src/lb_id_ocr/schema.py` for the contract.

### Batch (CLI)

```powershell
uv run python scripts/process_batch.py                # all of samples/
uv run python scripts/process_batch.py --samples-dir <dir>
uv run python scripts/process_batch.py --gpu
```

Prints per-file detail (raw OCR lines + JSON) and a summary table.

### HTTP API (FastAPI + Swagger)

```powershell
uv run python scripts/serve.py                        # CPU, 127.0.0.1:8000
uv run python scripts/serve.py --gpu                  # GPU
uv run python scripts/serve.py --host 0.0.0.0 --port 8080 --gpu
```

Endpoints:

- `POST /ocr` — multipart upload (`file=@card.pdf`), returns `OcrResult` JSON
- `GET /health` — liveness probe (`{"status":"ok"}`)
- `GET /docs` — interactive Swagger UI
- `GET /redoc` — alternative API browser
- `GET /openapi.json` — OpenAPI 3.1 spec

The engine warms on startup (one ~5-10 s model load) so the first request
isn't penalised. On GPU the first request still pays ~5-10 s of CUDA kernel
JIT compilation; subsequent requests are sub-second.

---

## 5. Production considerations

### Process management

`scripts/serve.py` wraps `uvicorn.run()`. For production, prefer running
uvicorn directly with a process supervisor (NSSM on Windows, systemd on
Linux):

```powershell
uv run uvicorn lb_id_ocr.api:app --host 0.0.0.0 --port 8000 --workers 1
```

**Use a single worker.** Each worker holds its own PaddleOCR engine
(~1 GB CPU / ~2 GB GPU). Multi-worker doesn't increase throughput on a
single GPU and quadruples memory on CPU. To scale horizontally, run multiple
instances behind a load balancer, not multiple workers per instance.

For GPU mode, set the env var `LB_ID_OCR_GPU=1` so `api.py` routes inference
through the GPU engine (the `--gpu` flag on `serve.py` does this automatically).

### Logging

Standard `logging` module. INFO-level messages cover:
- Image load (file + dimensions)
- OCR engine init
- Rotation-fallback firings
- OCR line counts

Set `LOG_LEVEL=DEBUG` for more detail. In production, route to a file or
journald via uvicorn's `--log-config`.

### Firewall / network

- Inbound: bind to `127.0.0.1` and front with nginx/Caddy/IIS for TLS
  termination and auth, OR bind to `0.0.0.0` on a trusted internal network
- Outbound: required only on first run for model download and (GPU) wheel
  install. Pre-warm offline by running `process_one.py` once on a test
  image, then copy `%USERPROFILE%\.paddlex\official_models\` to the
  production box.

### Authentication

Currently none — the service trusts all callers. For production deployment,
wrap behind an authenticated reverse proxy or add a FastAPI dependency for
API key / OAuth verification.

### Persistence

Stateless. No database, no on-disk uploads kept (temp files are deleted
after each request). All state is in-memory model weights + uvicorn workers.

---

## 6. Health check & monitoring

```bash
curl http://<host>:8000/health
# {"status":"ok"}
```

Recommended metrics to alert on:
- `/health` returning non-200 → restart
- `POST /ocr` p95 latency > 5 s on GPU → investigate (likely rotation
  fallback firing too often, or input image quality degraded)
- `status=rejected` rate > 10% of submissions → investigate input quality
  upstream (camera capture flow, scan settings)

---

## 7. Switching back to CPU (rollback)

If GPU is unavailable / broken:

1. Edit `pyproject.toml`: change `paddlepaddle-gpu==3.3.1` to
   `paddlepaddle==3.3.0`, flip index URL from `cu118/` to `cpu/`, change
   `[tool.uv.sources]` key from `paddlepaddle-gpu` to `paddlepaddle`.
2. `uv sync`
3. Run `scripts/serve.py` *without* `--gpu`.

Code paths are identical; only the inference backend changes.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `PreconditionNotMetError: cudnn64_8.dll ... not configured` | Missing cuDNN DLL | Re-run `scripts/install_cudnn.py` on the cuDNN ZIP |
| `Could not locate cublasLt64_11.dll` | Missing cuBLAS DLL | Run `scripts/install_cudnn.py` on the cuBLAS ZIP |
| `ConvertPirAttribute2RuntimeAttribute not support` | Paddle 3.3 PIR+oneDNN bug | Already handled — `enable_mkldnn=False` is set in `ocr.py` |
| OCR returns lines full of `�\xa0` | GPU recognizer mojibake on `٠` | Already handled — `_fix_gpu_mojibake` in `ocr.py` |
| All fields missing on every image | `paddlepaddle-gpu` installed but GPU not detected | Check `nvidia-smi`; verify driver, `paddle.is_compiled_with_cuda()` |
| `status=rejected` on a clearly valid card | Image rotated/upside down AND rotation fallback misfired | Capture the raw OCR lines (`raw_ocr_lines` in response); typically image quality is below the recognizer's threshold |
| First request very slow (10+ s on GPU) | CUDA kernel JIT compilation | Expected once per process. Warm via a no-op `POST /ocr` after startup |

---

## 9. File index

| File | Purpose |
|---|---|
| `pyproject.toml` | Deps, indexes, build config |
| `src/lb_id_ocr/schema.py` | Pydantic output models (the API contract) |
| `src/lb_id_ocr/ocr.py` | PaddleOCR wrapper + rotation fallback + cuDNN path registration |
| `src/lb_id_ocr/preprocess.py` | PDF/image loader |
| `src/lb_id_ocr/extract.py` | Arabic anchor-label field extraction |
| `src/lb_id_ocr/normalize.py` | Digit/date/Arabic cleanup |
| `src/lb_id_ocr/pipeline.py` | Orchestrator |
| `src/lb_id_ocr/api.py` | FastAPI app |
| `scripts/serve.py` | Server launcher |
| `scripts/process_one.py`, `scripts/process_batch.py` | CLIs |
| `scripts/install_cudnn.py` | CUDA/cuDNN DLL extractor |
| `CUDNN_SETUP.md` | Standalone cuDNN setup guide |
| `BUSINESS_AND_TECHNICAL.md` | What the system is and how it works |
