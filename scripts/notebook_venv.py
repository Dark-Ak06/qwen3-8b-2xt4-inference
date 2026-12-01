import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def ensure_venv(path, diagnostics, env, run_logged):
    python = path / "bin/python"

    def usable():
        if not python.is_file():
            return False
        try:
            prefix = subprocess.check_output(
                [str(python), "-I", "-c", "import sys; print(sys.prefix)"],
                env=env, text=True, stderr=subprocess.DEVNULL, timeout=15,
            ).strip()
            if prefix != str(path.resolve()):
                return False
            subprocess.run([str(python), "-I", "-m", "pip", "--version"], env=env,
                           check=True, capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            return False
        return True

    def cleanup():
        if path.is_symlink():
            path.unlink()
        elif path.exists():
            shutil.rmtree(path)

    if usable():
        return python
    cleanup()
    try:
        run_logged([sys.executable, "-m", "venv", path], diagnostics / "venv.log", env, 180)
    except (RuntimeError, TimeoutError):
        cleanup()
    except BaseException:
        cleanup()
        raise
    if usable():
        return python
    cleanup()
    try:
        with TemporaryDirectory(prefix="virtualenv-", dir=path.parent) as package_dir:
            run_logged([sys.executable, "-m", "pip", "install", "--target", package_dir, "virtualenv"],
                       diagnostics / "virtualenv_install.log", env, 180)
            run_logged([sys.executable, "-m", "virtualenv", path], diagnostics / "virtualenv.log",
                       {**env, "PYTHONPATH": package_dir}, 180)
        if not usable():
            raise RuntimeError("The new virtual environment failed Python or pip validation.")
    except BaseException:
        cleanup()
        raise
    return python
