import argparse
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic


AWQ_REPO = "Qwen/Qwen3-8B-AWQ"
AWQ_REVISION = "4da05a8edb55c6046cce958586c33b61da07bb79"
GPTQ_CT_REPO = "jy395/Qwen3-8B-gptq-w4a16-c1"
GPTQ_CT_REVISION = "27631508be0beaa85aeb83af4f45e407cfc7e701"
FP16_REPO = "Qwen/Qwen3-8B"
FP16_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PUBLIC_CHECKPOINTS = {"awq": (AWQ_REPO, AWQ_REVISION),
                      "compressed-tensors": (GPTQ_CT_REPO, GPTQ_CT_REVISION)}
W8A8_MODES = ("all-linear", "mlp-only")
ATTENTION_WEIGHTS = re.compile(r"model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj\.weight")
MLP_WEIGHTS = re.compile(r"model\.layers\.\d+\.mlp\.(gate|up|down)_proj\.weight")
WEIGHT_INDEX = "model.safetensors.index.json"
FP16_METADATA = ("config.json", "generation_config.json", "tokenizer.json",
                 "tokenizer_config.json", "vocab.json", "merges.txt")


def w8a8_config(mode):
    ignore = ["lm_head"]
    if mode == "mlp-only":
        # vLLM fuses Q/K/V, so the mixed profile leaves the entire attention group unquantized.
        ignore.append(r"re:.*\.self_attn\..*")
    return {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "format": "int-quantized",
        "ignore": ignore,
        "config_groups": {"group_0": {
            "targets": ["Linear"],
            "weights": {"type": "int", "num_bits": 8, "strategy": "channel", "symmetric": True, "dynamic": False},
            "input_activations": {"type": "int", "num_bits": 8, "strategy": "token",
                                  "symmetric": True, "dynamic": True},
        }},
    }


def check_checkpoint(path: Path, method: str, w8a8_mode=None) -> None:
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
    if w8a8_mode:
        if quant != w8a8_config(w8a8_mode):
            raise ValueError("Checkpoint metadata disagrees with the requested H7 W8A8 recipe.")
        return
    if method in {"awq", "gptq"} and quant.get("bits", quant.get("w_bit")) != 4:
        raise ValueError(f"Expected INT4 for QUANT={method}.")
    if method == "awq" and str(quant.get("version", "gemm")).lower() != "gemm":
        raise ValueError("Expected GEMM-packed AWQ weights.")
    if method == "compressed-tensors":
        groups = quant.get("config_groups") or {}
        if quant.get("format") != "pack-quantized" or not groups:
            raise ValueError("Expected pack-quantized W4A16 metadata.")
        for group in groups.values():
            weights = group.get("weights") or {}
            if (weights.get("type"), weights.get("num_bits"), weights.get("group_size"),
                    weights.get("symmetric")) != ("int", 4, 128, True) or group.get("input_activations") is not None:
                raise ValueError("Expected symmetric group-128 INT4 weights with unquantized activations.")


def derive_w8a8(source: Path, destination: Path, mode: str) -> None:
    """Derive a vLLM compressed-tensors checkpoint from weights alone, one shard at a time."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    index = json.loads((source / WEIGHT_INDEX).read_text(encoding="utf-8"))
    weights = index["weight_map"]
    compress = {name for name in weights if MLP_WEIGHTS.fullmatch(name)
                or (mode == "all-linear" and ATTENTION_WEIGHTS.fullmatch(name))}
    per_layer = 7 if mode == "all-linear" else 3
    if len(compress) != per_layer * config["num_hidden_layers"]:
        raise ValueError("Unexpected projection inventory in the pinned Qwen checkpoint.")

    for file in source.iterdir():
        if file.is_file() and file.suffix != ".safetensors" and file.name not in ("config.json", WEIGHT_INDEX):
            shutil.copyfile(file, destination / file.name)
    output_index = {}
    total_size = 0
    for shard in sorted(set(weights.values())):
        print(f"Deriving {mode} weights for {shard}", file=sys.stderr)
        tensors = {}
        with safe_open(source / shard, framework="pt", device="cpu") as original:
            for name in original.keys():
                tensor = original.get_tensor(name)
                if name in compress:
                    values = tensor.float()
                    scale = values.abs().amax(dim=1, keepdim=True) / 127
                    scale.masked_fill_(scale == 0, 1)
                    values.div_(scale).round_().clamp_(-127, 127)
                    tensor = values.to(torch.int8)
                    tensors[name.removesuffix(".weight") + ".weight_scale"] = scale
                tensors[name] = tensor
        save_file(tensors, destination / shard, metadata={"format": "pt"})
        output_index.update(dict.fromkeys(tensors, shard))
        total_size += sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    config["quantization_config"] = w8a8_config(mode)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (destination / WEIGHT_INDEX).write_text(json.dumps(
        {"metadata": {"total_size": total_size}, "weight_map": output_index}, indent=2
    ) + "\n", encoding="utf-8")


def complete_fp16_snapshot(path):
    try:
        index = json.loads((path / WEIGHT_INDEX).read_text(encoding="utf-8"))
        weights = index["weight_map"]
        if not isinstance(weights, dict):
            return False
        shards = set(weights.values())
        if not shards or any(not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name) for name in shards):
            return False
        sizes = [(path / name).stat().st_size for name in shards]
        return (all(size > 0 for size in sizes) and 0 < index["metadata"]["total_size"] <= sum(sizes)
                and all((path / name).stat().st_size > 0 for name in FP16_METADATA))
    except (KeyError, OSError, TypeError, ValueError):
        return False


def resolve_fp16(w8a8_mode):
    from huggingface_hub import constants, snapshot_download

    patterns = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model", "LICENSE", "README.md"]
    print(f"Using {FP16_REPO} at {FP16_REVISION}", file=sys.stderr)
    if not w8a8_mode:
        cached = Path(constants.HF_HUB_CACHE) / "models--Qwen--Qwen3-8B" / "snapshots" / FP16_REVISION
        if complete_fp16_snapshot(cached):
            print("Reusing complete pinned FP16 snapshot without a Hub request.", file=sys.stderr)
            return cached
        path = Path(snapshot_download(FP16_REPO, revision=FP16_REVISION, token=False, allow_patterns=patterns))
        if not complete_fp16_snapshot(path):
            raise ValueError("The pinned FP16 snapshot is missing checkpoint files or bytes.")
        return path

    cache = Path(constants.HF_HOME) / "derived"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / f"qwen3-8b-{FP16_REVISION}-w8a8-{w8a8_mode}-v1"
    if not destination.is_dir():
        source = resolve_fp16(None)
        check_checkpoint(source, "none")
        with TemporaryDirectory(dir=cache) as temporary:
            staging = Path(temporary) / "checkpoint"
            staging.mkdir()
            derive_w8a8(source, staging, w8a8_mode)
            try:
                staging.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve and validate the local serving checkpoint.")
    parser.add_argument("method", choices=("awq", "gptq", "compressed-tensors", "none"))
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--pinned-fp16", action="store_true")
    parser.add_argument("--w8a8-mode", choices=W8A8_MODES)
    args = parser.parse_args()
    path = args.path
    started = monotonic()
    try:
        if args.pinned_fp16 or args.w8a8_mode:
            expected = "compressed-tensors" if args.w8a8_mode else "none"
            if path is not None or args.method != expected or (args.pinned_fp16 and args.w8a8_mode):
                raise ValueError("Pinned H7 weights require the matching QUANT and no MODEL_DIR override.")
            path = resolve_fp16(args.w8a8_mode)
        if path is None:
            if args.method not in PUBLIC_CHECKPOINTS:
                raise ValueError(f"Set MODEL_DIR to a matching checkpoint for QUANT={args.method}.")
            from huggingface_hub import snapshot_download

            repo, revision = PUBLIC_CHECKPOINTS[args.method]
            print(f"Using {repo} at {revision}", file=sys.stderr)
            patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "LICENSE", "README.md"]
            if args.method == "compressed-tensors":
                patterns.append("*.jinja")
            path = Path(snapshot_download(
                repo, revision=revision, token=False, allow_patterns=patterns,
            ))
        check_checkpoint(path, args.method, args.w8a8_mode)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Checkpoint: {exc}\n")
    print(f"Checkpoint resolution and validation took {monotonic() - started:.1f} s.", file=sys.stderr)
    print(path.resolve())


if __name__ == "__main__":
    main()
