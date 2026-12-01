from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts.notebook_venv import ensure_venv


class NotebookVenvTests(unittest.TestCase):
    def test_missing_ensurepip_replaces_partial_environment(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            path = root / "venv"
            python = path / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            modules = []

            def run_logged(command, log, env, timeout):
                module = command[2]
                modules.append(module)
                self.assertFalse(path.exists())
                if module == "pip":
                    self.assertIn("virtualenv", command)
                    return
                python.parent.mkdir(parents=True)
                python.touch()
                if module == "venv":
                    raise RuntimeError("ensurepip is unavailable")
                self.assertTrue(Path(env["PYTHONPATH"]).is_dir())

            with patch("scripts.notebook_venv.subprocess.check_output", return_value=str(path.resolve())), \
                 patch("scripts.notebook_venv.subprocess.run",
                       side_effect=[subprocess.CalledProcessError(1, "pip"), None, None]) as probe:
                self.assertEqual(ensure_venv(path, root, {}, run_logged), python)
                unused = Mock()
                self.assertEqual(ensure_venv(path, root, {}, unused), python)
                unused.assert_not_called()
                self.assertEqual(probe.call_count, 3)
            self.assertEqual(modules, ["venv", "pip", "virtualenv"])
