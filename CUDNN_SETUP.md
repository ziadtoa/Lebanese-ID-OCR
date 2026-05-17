# GPU + cuDNN setup

PaddlePaddle 3.3's CUDA 11.8 wheel needs cuDNN 8.9 at runtime. The Windows cuDNN
DLLs aren't bundled with the paddle wheel and the `nvidia-cudnn-cu12` PyPI
download is too slow on most non-Asian networks (~3 KB/s). Do this once,
manually, then keep the DLLs around.

## Step 1 — Download cuDNN 8.9.7 (Windows x64, ~670 MB)

Direct ZIP from NVIDIA's open redist (no login required):

```
https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-8.9.7.29_cuda11-archive.zip
```

A browser download manager (Chrome/Edge/Firefox) typically gets meaningfully
better throughput than `curl`/`uv` on this URL — leave it running overnight.

## Step 2 — Install via the helper script

Once the ZIP has finished, run:

```powershell
uv run python scripts/install_cudnn.py "C:\path\to\cudnn-windows-x86_64-8.9.7.29_cuda11-archive.zip"
```

It extracts just the `bin/*.dll` files into the venv at
`.venv/Lib/site-packages/nvidia/cudnn/bin/` and verifies the required
`cudnn64_8.dll` is in place.

## Step 3 — Flip the project to GPU paddle

In `pyproject.toml`:

- Change `paddlepaddle==3.3.0` to `paddlepaddle-gpu==3.3.1`.
- Change the `[[tool.uv.index]]` URL from `…/cpu/` to `…/cu118/` and rename to
  `paddle-gpu`.
- Change `[tool.uv.sources]` from `paddlepaddle` to `paddlepaddle-gpu`.

Then:

```powershell
uv sync
uv run python scripts/serve.py
```

The server's `--gpu` flag (and `process_one.py --gpu`) will route inference to
the GPU. Expected: ~1–2 s/card vs ~10 s/card on CPU.

## Verifying

```powershell
uv run python -c "import paddle; print('cuda:', paddle.is_compiled_with_cuda(), 'count:', paddle.device.cuda.device_count())"
```

Should print `cuda: True count: 1`.

If you see `PreconditionNotMetError: cudnn64_8.dll … is not configured`, the
DLL is missing or not on `PATH`. The helper script adds it via Python's
`os.add_dll_directory()` at module import (see `src/lb_id_ocr/ocr.py`).
