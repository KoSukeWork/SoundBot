"""PyInstaller runtime hook for GPU builds: find CUDA libraries outside the app.

CUDA libraries are several times larger than the rest of the application and
rarely change, so a GPU build keeps them in their own folder, named by
SOUNDBOT_CUDA_DIR. Without them torch cannot even be imported, so stop here with
a message that says what is missing rather than a bare DLL load failure.
"""
import os
import sys

if sys.argv[1:2] not in (["--mcp"], ["--native-storage"]):
    _directory = os.environ.get("SOUNDBOT_CUDA_DIR", "").strip()
    if not _directory or not os.path.isfile(os.path.join(_directory, "torch_cuda.dll")):
        print(
            "SoundBot GPU libraries not found: SOUNDBOT_CUDA_DIR must name the folder "
            f"holding torch_cuda.dll (currently {_directory!r}).",
            file=sys.stderr,
            flush=True,
        )
        sys.exit(78)

    os.add_dll_directory(_directory)
    # Libraries that torch loads on first use search PATH, not the directory above.
    os.environ["PATH"] = _directory + os.pathsep + os.environ.get("PATH", "")
