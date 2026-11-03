import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import build_gpu  # noqa: E402

HOOK = ROOT / "backend" / "pyi_rth_external_cuda.py"


class CudaLibraryTests(unittest.TestCase):
    def test_only_cuda_libraries_leave_the_app(self):
        for name in ("torch_cuda.dll", "cublasLt64_12.dll", "cudart64_12.dll", "nvrtc64_120_0.dll"):
            self.assertTrue(build_gpu.is_cuda_library(name), name)
        for name in ("torch_cpu.dll", "torch_python.dll", "c10_cuda.dll", "uv.dll", "torch_cuda.lib"):
            self.assertFalse(build_gpu.is_cuda_library(name), name)

    def test_moving_leaves_the_rest_in_place(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            library = root / "bundle" / "_internal" / "torch" / "lib"
            library.mkdir(parents=True)
            (library / "torch_cuda.dll").write_bytes(b"12345")
            (library / "torch_cpu.dll").write_bytes(b"1")
            moved = build_gpu.move_cuda_libraries(root / "bundle", root / "runtime")
            self.assertEqual(moved, 5)
            self.assertTrue((root / "runtime" / "torch_cuda.dll").is_file())
            self.assertFalse((library / "torch_cuda.dll").exists())
            self.assertTrue((library / "torch_cpu.dll").is_file())

    def test_a_bundle_without_cuda_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "bundle").mkdir()
            with self.assertRaises(RuntimeError):
                build_gpu.move_cuda_libraries(root / "bundle", root / "runtime")


class RuntimeHookTests(unittest.TestCase):
    def run_hook(self, directory):
        environment = {**os.environ, "SOUNDBOT_CUDA_DIR": directory}
        return subprocess.run(
            [sys.executable, str(HOOK)], env=environment, capture_output=True, text=True
        )

    @unittest.skipUnless(sys.platform == "win32", "CUDA DLL search is Windows only")
    def test_a_folder_with_the_libraries_is_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "torch_cuda.dll").write_bytes(b"")
            self.assertEqual(self.run_hook(folder).returncode, 0)

    def test_missing_libraries_stop_with_a_message_naming_the_setting(self):
        for directory in ("", "Z:/does/not/exist"):
            result = self.run_hook(directory)
            self.assertEqual(result.returncode, 78)
            self.assertIn("SOUNDBOT_CUDA_DIR", result.stderr)

    def test_the_app_recognises_the_exit_code_of_the_hook(self):
        main_js = (ROOT / "main.js").read_text(encoding="utf-8")
        self.assertIn("MISSING_GPU_LIBRARIES_EXIT_CODE = 78;", main_js)


class PackagingConfigTests(unittest.TestCase):
    def test_the_gpu_installer_leaves_out_the_model_but_keeps_the_backend(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        script = "console.log(JSON.stringify(require('./scripts/electron-builder-gpu.js')))"
        output = subprocess.run(
            [node, "-e", script], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
        destinations = [item["to"] for item in json.loads(output)["extraResources"]]
        self.assertEqual(destinations, ["backend/soundbot-backend"])

    def test_the_release_build_does_not_use_the_hook(self):
        spec = (ROOT / "backend" / "main.spec").read_text(encoding="utf-8")
        self.assertIn("os.environ.get('SOUNDBOT_EXTERNAL_CUDA') == '1'", spec)
        package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))
        self.assertIn("models", [item["to"] for item in package["build"]["extraResources"]])


if __name__ == "__main__":
    unittest.main()
