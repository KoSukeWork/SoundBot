"""Build the optional Windows CUDA worker and SoundBot installer."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import build

ROOT = Path(__file__).resolve().parents[1]
CUDA_PREFIXES = (
    "torch_cuda", "cublas", "cudart", "cudnn", "cufft", "cupti", "curand",
    "cusolver", "cusparse", "nvjitlink", "nvrtc",
)
INSTALLER_LIMIT = 2 * 1024 ** 3


def is_cuda_library(path: Path):
    return path.suffix.lower() == ".dll" and path.name.lower().startswith(CUDA_PREFIXES)


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").digest()


def externalize_cuda(bundle: Path, destination: Path):
    libraries = {path.name: path for path in bundle.rglob("*.dll") if is_cuda_library(path)}
    if "torch_cuda.dll" not in libraries:
        raise RuntimeError("The worker must be built with a CUDA-enabled Torch wheel")
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in libraries.items():
        existing = destination / name
        if existing.exists() and (source.stat().st_size != existing.stat().st_size
                                  or checksum(source) != checksum(existing)):
            raise RuntimeError(f"CUDA library differs from {existing}. Select a new runtime directory.")
    with TemporaryDirectory(prefix="soundbot-cuda-", dir=destination) as temporary:
        for name, source in libraries.items():
            target = destination / name
            if not target.exists():
                staging = Path(temporary) / name
                shutil.copy2(source, staging)
                os.replace(staging, target)
            source.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--native-media", type=Path, help="Staged by prepare_native_media.sh")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker-only", action="store_true")
    args = parser.parse_args()
    build.resolve_native_target("windows")
    if not args.worker_only and args.native_media is None:
        parser.error("--native-media is required unless --worker-only is set")
    runtime = args.runtime_dir.resolve()
    build.verify_packaged_models(runtime / "models")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="soundbot-freeze-") as temporary:
        subprocess.run([
            sys.executable, "-m", "PyInstaller", "--noconfirm",
            "--workpath", temporary, "--distpath", str(out / "gpu-backend"),
            str(ROOT / "gpu/backend/main.spec"),
        ], cwd=ROOT, env={**os.environ, "SOUNDBOT_EXTERNAL_CUDA": "1"}, check=True)
    worker = out / "gpu-backend/soundbot-backend"
    build.verify_native_backend_bundle(worker)
    externalize_cuda(worker, runtime / "cuda")
    if args.worker_only:
        print(worker)
        return
    target = out / "native"
    subprocess.run([
        "node", str(ROOT / "scripts/pack_rust.mjs"), "--release",
        "--native-media", str(args.native_media.resolve()),
        "--cuda-worker", str(worker), "--out", str(target),
    ], cwd=ROOT, check=True)
    [installer] = (target / "installer").glob("SoundBot-CUDA-Setup-*.exe")
    if installer.stat().st_size >= INSTALLER_LIMIT:
        raise RuntimeError(f"Installer exceeds the NSIS size limit: {installer}")
    print(installer)
    print(f"SOUNDBOT_MODELS_PATH = {runtime / 'models'}")
    print(f"SOUNDBOT_CUDA_DIR = {runtime / 'cuda'}")


if __name__ == "__main__":
    main()
