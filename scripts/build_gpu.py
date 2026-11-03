#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a Windows installer for GPU machines, with no model or CUDA libraries.

Together those are about 4.6 GB, more than an NSIS installer can hold, and they
rarely change. They stay in a runtime folder that the app finds through two
environment variables, so upgrading the app does not touch them:

    SOUNDBOT_MODELS_PATH = <runtime>\\models
    SOUNDBOT_CUDA_DIR    = <runtime>\\cuda

Run it with the Python from scripts/setup-gpu.ps1, plus the build tools:

    uv pip install --python .venv-gpu313/Scripts/python.exe -r backend/requirements-build.txt
    .venv-gpu313/Scripts/python.exe scripts/build_gpu.py --runtime-dir <runtime>
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build as release_build  # noqa: E402

BACKEND_BUNDLE = release_build.DIST_DIR / "backend" / "soundbot-backend"
BUILDER_CONFIG = Path("scripts") / "electron-builder-gpu.js"
INSTALLER_LIMIT = 2 * 1024 ** 3
CUDA_LIBRARY_PREFIXES = (
    "torch_cuda",
    "cublas",
    "cudart",
    "cudnn",
    "cufft",
    "cupti",
    "curand",
    "cusolver",
    "cusparse",
    "nvjitlink",
    "nvrtc",
)


def is_cuda_library(name: str) -> bool:
    """Whether a file is a CUDA library that a GPU build keeps outside the app."""
    lowered = name.casefold()
    return lowered.endswith(".dll") and lowered.startswith(CUDA_LIBRARY_PREFIXES)


def move_cuda_libraries(bundle: Path, destination: Path) -> int:
    """Move CUDA libraries out of a frozen backend. Returns the bytes moved."""
    moved = 0
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(bundle.rglob("*.dll")):
        if not is_cuda_library(path.name):
            continue
        moved += path.stat().st_size
        os.replace(path, destination / path.name)
    if not (destination / "torch_cuda.dll").is_file():
        raise RuntimeError(f"冻结后端里没有 torch_cuda.dll，这不是 GPU 环境: {bundle}")
    return moved


def verify_unpacked(unpacked: Path) -> None:
    """The installer must hold a working backend but neither external part."""
    resources = unpacked / "resources"
    backend = resources / "backend" / "soundbot-backend"
    release_build.verify_native_backend_bundle(backend)
    release_build.verify_frozen_runtime_assets(backend, "windows")
    if (resources / "models").exists():
        raise RuntimeError("安装包里不应该有模型目录")
    left = [path.name for path in backend.rglob("*.dll") if is_cuda_library(path.name)]
    if left:
        raise RuntimeError(f"安装包里不应该有 CUDA 库: {left}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runtime-dir", type=Path, required=True)
    arguments = parser.parse_args()
    runtime = arguments.runtime_dir.resolve()

    release_build.resolve_native_target("windows")
    release_build.verify_release_metadata()
    release_build.verify_packaged_models(runtime / "models")
    release_build.clean_build_dirs()

    os.environ["SOUNDBOT_EXTERNAL_CUDA"] = "1"
    release_build.build_backend(install_dependencies=False)
    moved = move_cuda_libraries(BACKEND_BUNDLE, runtime / "cuda")
    release_build.log(f"CUDA 库已移到 {runtime / 'cuda'} ({moved / 1024 ** 3:.2f} GB)")

    release_build.run_command(
        ["npx", "--no-install", "electron-builder", "--win", "--x64",
         "--config", str(BUILDER_CONFIG)],
        cwd=release_build.PROJECT_ROOT,
        env=release_build.official_npm_environment(),
        capture=False,
    )

    verify_unpacked(release_build.ELECTRON_DIST_DIR / "win-unpacked")
    installers = sorted(release_build.ELECTRON_DIST_DIR.glob("*.exe"))
    if len(installers) != 1:
        raise RuntimeError(f"应该恰好有一个安装包，实际: {[item.name for item in installers]}")
    size = installers[0].stat().st_size
    if size >= INSTALLER_LIMIT:
        raise RuntimeError(f"安装包达到 2 GiB 上限: {installers[0]}")
    release_build.log(f"安装包: {installers[0]} ({size / 1024 ** 2:.0f} MB)", "SUCCESS")
    release_build.log(f"SOUNDBOT_MODELS_PATH = {runtime / 'models'}")
    release_build.log(f"SOUNDBOT_CUDA_DIR = {runtime / 'cuda'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
