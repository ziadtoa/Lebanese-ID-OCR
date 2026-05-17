"""Extract NVIDIA CUDA/cuDNN DLLs from a redist archive into the project venv.

Usage:
    uv run python scripts/install_cudnn.py <path-to-zip-or-whl>

Accepts any NVIDIA Windows redistributable ZIP (the open
https://developer.download.nvidia.com/compute/cudnn/... and
https://developer.download.nvidia.com/compute/cuda/redist/... archives) or the
matching PyPI wheel. Extracts every .dll under bin/ into
.venv/Lib/site-packages/nvidia/cudnn/bin/ (a single directory we register with
os.add_dll_directory at module import).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

REQUIRED_DLLS = (
    "cudnn64_8.dll",
    "cudnn_ops_infer64_8.dll",
    "cudnn_cnn_infer64_8.dll",
    "cudnn_adv_infer64_8.dll",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Install cuDNN DLLs into the project venv.")
    parser.add_argument("archive", type=Path,
                        help="Path to the cuDNN ZIP or the PyPI wheel.")
    args = parser.parse_args()

    if not args.archive.exists():
        print(f"ERROR: file not found: {args.archive}", file=sys.stderr)
        return 1

    venv_target = (
        Path(__file__).resolve().parent.parent
        / ".venv" / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin"
    )
    venv_target.mkdir(parents=True, exist_ok=True)

    copied: dict[str, int] = {}
    with zipfile.ZipFile(args.archive) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if not name.endswith(".dll"):
                continue
            # NVIDIA redist ZIPs put DLLs under a bin/ subdir; PyPI wheels put
            # them under nvidia/<lib>/bin/. Accept either layout — match on the
            # parent path containing "bin".
            if "/bin/" not in member.replace("\\", "/"):
                continue
            dest = venv_target / name
            with zf.open(member) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            copied[name] = dest.stat().st_size

    if not copied:
        print("ERROR: no cudnn DLLs found in the archive.", file=sys.stderr)
        return 1

    print(f"Extracted {len(copied)} DLL(s) into {venv_target}:")
    for name, size in sorted(copied.items()):
        print(f"  {name:32s} {size / (1024*1024):7.1f} MB")

    # REQUIRED_DLLS is only meaningful for the cuDNN archive; for other archives
    # we don't sanity-check (paddle will tell us if anything's missing on first run).
    if "cudnn" in args.archive.stem.lower():
        missing = [name for name in REQUIRED_DLLS if name not in copied]
        if missing:
            print(f"\nWARN: missing required cuDNN DLLs: {missing}", file=sys.stderr)
            return 2
        print("\nAll required cuDNN DLLs present.")
    else:
        print("\nDLLs extracted. Re-run paddle to confirm nothing else is missing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
