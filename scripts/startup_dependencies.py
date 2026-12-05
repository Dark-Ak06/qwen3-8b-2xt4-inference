import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
import subprocess
import sys


def dependencies_ready(requirements, constraint):
    try:
        from packaging.requirements import Requirement

        for text in requirements:
            requirement = Requirement(text)
            if version(requirement.name) not in requirement.specifier:
                return False
        if constraint:
            # The reference lock has one exact pin per line. Let pip handle
            # other constraint formats and a changed or incomplete lock.
            for line in Path(constraint).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if not re.fullmatch(r"[\w.-]+==[^\s;*]+", line):
                    return False
                requirement = Requirement(line)
                if version(requirement.name) not in requirement.specifier:
                    return False
    except (ImportError, OSError, ValueError, PackageNotFoundError):
        return False
    return subprocess.run([sys.executable, "-m", "pip", "check"], check=False).returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Reuse verified startup dependencies or install them in one pass.")
    parser.add_argument("vllm_version")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--wheels-dir", type=Path)
    args = parser.parse_args()
    requirements = [f"vllm=={args.vllm_version}", "aiohttp>=3.9", "uvloop"]
    if args.benchmark:
        requirements.extend(("wrapt", "pyarrow"))
    if dependencies_ready(requirements, os.environ.get("PIP_CONSTRAINT")):
        print("Reusing verified installed dependencies.", flush=True)
        return
    command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *requirements]
    if args.wheels_dir:
        command.extend(("--no-index", "--find-links", str(args.wheels_dir)))
    print("Installing startup dependencies.", flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
