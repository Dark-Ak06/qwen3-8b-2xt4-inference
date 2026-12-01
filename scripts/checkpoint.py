import argparse
import json
from pathlib import Path
import sys


AWQ_REPO = "Qwen/Qwen3-8B-AWQ"
AWQ_REVISION = "4da05a8edb55c6046cce958586c33b61da07bb79"


def check_checkpoint(path: Path, method: str) -> None:
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if (config.get("model_type"), config.get("num_hidden_layers"), config.get("hidden_size")) != ("qwen3", 36, 4096):
        raise ValueError("Expected a Qwen3-8B checkpoint.")

    quant = config.get("quantization_config")
    for name, expected in (("quantize_config.json", "gptq"), ("quant_config.json", "awq")):
        sidecar = path / name
        if quant is None and sidecar.is_file():
            quant = json.loads(sidecar.read_text(encoding="utf-8"))
            quant.setdefault("quant_method", expected)
    if method == "none" and quant is None:
        return
    if not isinstance(quant, dict) or quant.get("quant_method") != method:
        raise ValueError(f"QUANT={method} disagrees with the checkpoint's quantization metadata.")
    if method in {"awq", "gptq"} and quant.get("bits", quant.get("w_bit")) != 4:
        raise ValueError(f"Expected INT4 for QUANT={method}.")
    if method == "awq" and str(quant.get("version", "gemm")).lower() != "gemm":
        raise ValueError("Expected GEMM-packed AWQ weights.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve and validate the local serving checkpoint.")
    parser.add_argument("method", choices=("awq", "gptq", "none"))
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    path = args.path
    try:
        if path is None:
            if args.method != "awq":
                raise ValueError(f"Set MODEL_DIR to a matching checkpoint for QUANT={args.method}.")
            from huggingface_hub import snapshot_download

            print(f"Using {AWQ_REPO} at {AWQ_REVISION}", file=sys.stderr)
            path = Path(snapshot_download(
                AWQ_REPO, revision=AWQ_REVISION, token=False,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE", "README.md"],
            ))
        check_checkpoint(path, args.method)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Checkpoint: {exc}\n")
    print(path.resolve())


if __name__ == "__main__":
    main()
