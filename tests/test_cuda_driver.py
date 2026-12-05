import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts.h2_experiment import ROOT


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc") and shutil.which("readelf"),
                     "Requires a Linux compiler and ELF inspection tools")
class CudaDriverLinkTests(unittest.TestCase):
    def test_resolves_versioned_driver_and_links_without_a_runtime_search_path(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            driver = root / "driver"
            driver.mkdir()
            real = driver / "libcuda.so.580.178.04"
            subprocess.run(["cc", "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1", "-x", "c", "-", "-o", str(real)],
                           input=(
                               "#include <stdlib.h>\n"
                               "int cuInit(unsigned flags) { return getenv(\"TEST_STUB\") ? 34 : flags; }\n"
                               "int cuDeviceGetCount(int *count) { *count = 2; return 0; }\n"
                               "int cuDeviceGet(int *dev, int ordinal) { *dev = ordinal; return 0; }\n"
                               "int cuDeviceGetAttribute(int *val, int attr, int dev) {\n"
                               "    *val = attr == 75 ? 7 : getenv(\"TEST_SM70\") ? 0 : 5;\n"
                               "    return 0;\n"
                               "}\n"
                           ), text=True, check=True, capture_output=True)
            (driver / "libcuda.so.1").symlink_to(real.name)
            env = {**os.environ, "LD_LIBRARY_PATH": str(driver)}
            command = [sys.executable, str(ROOT / "scripts/cuda_driver.py"), str(root / "cache")]
            probe = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            link_directory = Path(probe.stdout.strip())
            self.assertEqual((link_directory / "libcuda.so").resolve(strict=True), real)
            self.assertIn("two visible SM75 devices", probe.stderr)
            second = subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            self.assertEqual(second.stdout, probe.stdout)

            plugin = root / "plugin.so"
            subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-x", "none",
                            "-lcuda", f"-L{link_directory}", "-lcuda", "-o", str(plugin)],
                           input="extern int cuInit(unsigned); int probe(void) { return cuInit(0); }\n",
                           text=True, check=True, capture_output=True)
            tags = subprocess.check_output(["readelf", "-d", plugin], text=True)
            self.assertIn("Shared library: [libcuda.so.1]", tags)
            self.assertNotIn("RPATH", tags)
            self.assertNotIn("RUNPATH", tags)
            subprocess.run([sys.executable, "-c", "import ctypes, sys; sys.exit(ctypes.CDLL(sys.argv[1]).probe())",
                            str(plugin)], env=env, check=True, capture_output=True)

            for marker, error in (("TEST_SM70", "reports SM70"), ("TEST_STUB", "CUDA driver error 34")):
                with self.subTest(marker=marker):
                    rejected = subprocess.run(command, env={**env, marker: "1"}, capture_output=True, text=True)
                    self.assertEqual(rejected.returncode, 1)
                    self.assertIn(error, rejected.stderr)
                    self.assertEqual(rejected.stdout, "")

            stubs = root / "stubs"
            stubs.mkdir()
            (stubs / "libcuda.so.1").symlink_to(real)
            rejected = subprocess.run(command, env={**env, "LD_LIBRARY_PATH": str(stubs)},
                                      capture_output=True, text=True)
            self.assertEqual(rejected.returncode, 1)
            self.assertIn("selected a CUDA toolkit stub", rejected.stderr)
