import csv
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.checkpoint import WEIGHT_INDEX, check_checkpoint, derive_w8a8
from scripts.experiment_history import FIELDS, normalize, quality_passes
from scripts.h2_experiment import INT8_KERNEL, config_for, experiment, profiled_launch


class H7PrecisionTests(unittest.TestCase):
    @unittest.skipUnless(all(find_spec(name) for name in ("torch", "safetensors", "numpy")),
                         "Requires CPU Torch, safetensors and NumPy")
    def test_derives_sharded_int8_and_leaves_ignored_weights_and_tokenizer_intact(self):
        import torch
        from safetensors.torch import load_file, save_file

        base = dict(model_type="qwen3", num_hidden_layers=36, hidden_size=4096)
        weight = torch.tensor([[254, 128, -64], [0, 0, 0]], dtype=torch.bfloat16)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "source"
            source.mkdir()
            (source / "config.json").write_text(json.dumps(base), encoding="utf-8")
            (source / "tokenizer.json").write_bytes(b'{"version":"1.0"}')
            index = {}
            for group, projections in (("self_attn", ("q", "k", "v", "o")),
                                       ("mlp", ("up", "gate", "down"))):
                shard = f"{group}.safetensors"
                tensors = {f"model.layers.{layer}.{group}.{projection}_proj.weight": weight.clone()
                           for layer in range(36) for projection in projections}
                if group == "mlp":
                    tensors["lm_head.weight"] = weight.clone()
                save_file(tensors, source / shard)
                index.update(dict.fromkeys(tensors, shard))
            (source / WEIGHT_INDEX).write_text(json.dumps({"weight_map": index}), encoding="utf-8")

            for mode in ("all-linear", "mlp-only"):
                with self.subTest(mode=mode):
                    destination = folder / mode
                    destination.mkdir()
                    derive_w8a8(source, destination, mode)
                    check_checkpoint(destination, "compressed-tensors", mode)
                    output_index = json.loads((destination / WEIGHT_INDEX).read_text(encoding="utf-8"))
                    self.assertEqual(len(output_index["weight_map"]) - len(index), 252 if mode == "all-linear" else 108)
                    self.assertEqual((destination / "tokenizer.json").read_bytes(), (source / "tokenizer.json").read_bytes())
                    mlp = load_file(destination / "mlp.safetensors")
                    self.assertTrue(torch.equal(mlp["lm_head.weight"], weight))
                    self.assertEqual(mlp["lm_head.weight"].dtype, torch.bfloat16)
                    prefix = "model.layers.0.mlp.gate_proj"
                    self.assertEqual(mlp[prefix + ".weight"].dtype, torch.int8)
                    self.assertEqual(mlp[prefix + ".weight"].tolist(), [[127, 64, -32], [0, 0, 0]])
                    self.assertEqual(mlp[prefix + ".weight_scale"].dtype, torch.float32)
                    self.assertEqual(mlp[prefix + ".weight_scale"].tolist(), [[2.0], [1.0]])
                    attention = load_file(destination / "self_attn.safetensors")
                    prefix = "model.layers.0.self_attn.q_proj"
                    expected_dtype = torch.int8 if mode == "all-linear" else torch.bfloat16
                    self.assertEqual(attention[prefix + ".weight"].dtype, expected_dtype)
                    self.assertEqual(prefix + ".weight_scale" in attention, mode == "all-linear")

    def test_int8_profiles_change_only_precision_and_require_cutlass_on_both_cards(self):
        control = config_for("H6.1")
        args = dict(max_num_seqs=32, max_num_batched_tokens=2048, max_model_len=8192,
                    gpu_memory_utilization=.9, quantization="compressed-tensors", attention_backend="TRITON_ATTN")
        base_log = f"non-default args: {args!r}\nGPU KV cache size: 20,480 tokens\n"
        with TemporaryDirectory() as temp:
            launch = Path(temp)
            logs = [launch / f"replica_{index}.log" for index in range(2)]
            for profile, mode in (("H7.1", "all-linear"), ("H7.2", "mlp-only")):
                config = config_for(profile)
                self.assertEqual(config, {**control, "quantization": "compressed-tensors", "w8a8_mode": mode})
                for log in logs:
                    log.write_text(base_log + INT8_KERNEL, encoding="utf-8")
                self.assertEqual(len(profiled_launch(launch, config)), 2)
                logs[1].write_text(base_log, encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "Replica 1.*CUTLASS INT8"):
                    profiled_launch(launch, config)

    def test_fp16_ngram_checks_tp2_and_requested_verification(self):
        config = config_for("H7.3")
        self.assertEqual(set(config), {"architecture", "scenarios", "ngram_tokens"})
        args = dict(tensor_parallel_size=2, dtype="half",
                    speculative_config=dict(method="ngram", num_speculative_tokens=2,
                                            prompt_lookup_min=2, prompt_lookup_max=4))
        with TemporaryDirectory() as temp:
            launch = Path(temp)
            log = launch / "replica_0.log"
            log.write_text(f"non-default args: {args!r}\nGPU KV cache size: 58,368 tokens\n", encoding="utf-8")
            self.assertEqual(profiled_launch(launch, config)[0]["kv_capacity_tokens"], 58368)
            args["speculative_config"]["num_speculative_tokens"] = 3
            log.write_text(f"non-default args: {args!r}\nGPU KV cache size: 58,368 tokens\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "requested n-gram"):
                profiled_launch(launch, config)

    def test_screening_requires_distinct_current_commit_quality_attempts(self):
        quality = normalize(dict(attempt="H7.1-20261204T130000Z-aabbccdd", experiment="H7.1", commit="current",
                                 mode="quality-only", status="complete", scenario="Quality",
                                 quality_correct=222, quality_n=300))
        other = dict(quality, attempt="H7.1-20261204T130500Z-aabbccdd")
        self.assertEqual(quality_passes([quality, quality, {**other, "commit": "old"}], "H7.1", "current"), 1)
        self.assertEqual(quality_passes([quality, other], "H7.1", "current"), 2)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            history = folder / "experiment_comparison.csv"
            with history.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows([quality, quality, {**other, "quality_correct": "221"}])
            with patch("scripts.h2_experiment.subprocess.check_output", return_value="current\n"):
                with self.assertRaisesRegex(ValueError, "requires two complete Quality-only"):
                    experiment("H7.1", folder / "output", folder / "scratch", "S2", history=history)
            self.assertFalse((folder / "output").exists())
