$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
    uv venv .venv-gpu313 --python 3.13 --allow-existing
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.13 environment' }
    uv --native-tls pip install --python .venv-gpu313/Scripts/python.exe -r gpu/backend/requirements.txt --overrides gpu/backend/requirements-gpu-overrides.txt --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the GPU worker dependencies' }
    uv --native-tls pip install --python .venv-gpu313/Scripts/python.exe -r gpu/backend/requirements-build.txt
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the GPU build dependencies' }
    npm.cmd ci
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the Electron dependencies' }
    & .venv-gpu313/Scripts/python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name())"
    if ($LASTEXITCODE -ne 0) { throw 'CUDA is unavailable' }
} finally {
    Pop-Location
}
