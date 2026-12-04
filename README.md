# Qwen3-8B Inference on 2x T4

## Project goal

Build a Kaggle contest inference server for Qwen3-8B on two NVIDIA T4 GPUs with 16 GB VRAM each. Improve contest goodput while preserving answer accuracy and keeping errors within the contest limits.

## Hypotheses

| # | Hypothesis | Expectation | Result / numbers | Verdict |
| --- | --- | --- | --- | --- |
| H0 | Baseline reproduction | Reproduce the baseline on 2x T4 and record goodput for S1–S4, errors, accuracy, and score. | Pending | Pending GPU run |
| H1 | Two INT4 single-GPU replicas and a router | One replica per T4 improves concurrent goodput over H0 while preserving accuracy. | Pending | Pending |
| H2 | EAGLE3 on one replica | Speculative decoding improves output token rate on that replica within its VRAM budget. | Pending | Pending |
| H3 | Prefix-aware routing | Sending requests with shared prefixes to the same replica increases cache hits and lowers time to first token. | Pending | Pending |
| H4 | vLLM flag tuning | Tuning batch and concurrency limits improves goodput without exceeding the VRAM budget. | Pending | Pending |
| H5 | Admission control with HTTP 429 | Rejecting excess requests during overload reduces timeouts. Measure the rejection rate and its effect on contest score. | Pending | Pending |

## Weights

- The organizer FP16 baseline uses `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218` and casts its weights to FP16 for TP2. [Pinned Qwen checkpoint and license](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
- The INT4 runs use `Qwen/Qwen3-8B-AWQ` at `4da05a8edb55c6046cce958586c33b61da07bb79`. The public snapshot is Apache-2.0 and uses 4-bit GEMM-packed AWQ, group size 128, and zero points. [Pinned Qwen checkpoint and license](https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79)
- [`scripts/checkpoint.py`](scripts/checkpoint.py) downloads the pinned AWQ snapshot anonymously and checks the checkpoint metadata, or validates a local `MODEL_DIR`.

## Third-party code and licenses

- vLLM 0.34.0, matching the organizer baseline, Apache-2.0. [vLLM license](https://github.com/vllm-project/vllm/blob/v0.34.0/LICENSE)
- aiohttp and yarl, Apache-2.0. [aiohttp license](https://github.com/aio-libs/aiohttp/blob/master/LICENSE.txt), [yarl license](https://github.com/aio-libs/yarl/blob/master/LICENSE)
- uvloop, MIT or Apache-2.0. [uvloop license](https://github.com/MagicStack/uvloop#license)

## Quick start

For the first Kaggle GPU session, import `notebooks/first_gpu_session.ipynb` and run its bootstrap cell. The cell clones the public repository into `/kaggle/working/qwen3-8b-2xt4-inference` or fast-forwards an existing project checkout on `main`.

Use [the first GPU session notebook](notebooks/first_gpu_session.ipynb) for the organizer baseline, single-replica AWQ diagnostic, dual-replica benchmark, and same-session comparison. The [pre-GPU audit](docs/pre_gpu_audit.md) lists the remaining validation.

On Kaggle with GPU T4 x2 and Internet enabled, run this from the repository root. A clean online launch requires enough space for the CUDA 13 packages and model weights, and a compatible NVIDIA driver.

```bash
bash scripts/start.sh
```

The launcher installs packages, resolves the pinned AWQ weights and waits for the router and both replicas to return healthy within its 14-minute startup budget. The API listens at `http://127.0.0.1:8000/v1` by default. Logs are under `logs/`, or `START_LOG_DIR` if set. Use `START_FOREGROUND=1` to keep the launcher attached and shut down its service groups with Ctrl+C or SIGTERM. The default command leaves the healthy services running when it returns. Set `REPLICA_COUNT=1` for a direct one-GPU diagnostic on the first configured port.

Set flags in `configs/default.env` or load an override file with `CONFIG_FILE`. If using local weights, set `MODEL_DIR` to their directory and `QUANT` to `awq`, `gptq`, or `none` to match the checkpoint. GPTQ requires a separately sourced compatible INT4 checkpoint. `PORTS` lists the public API, replica 0, and replica 1 ports in that order. `GPU_DEVICES` can list GPU UUIDs or CUDA device IDs and defaults to the inherited CUDA visibility list or `0,1`. The first-session notebook leaves the existing speculative decoding options disabled.

## Router configuration

- `BACKENDS` is a comma-separated list of base URLs. The launcher derives it from the two replica ports by default.
- Below `IDLE_THRESHOLD` (default `1`), the router prefers the least-loaded backend in `PREFERRED_IDLE` (default `0`, a zero-based backend index). Set the threshold to `0` to use sticky routing even when the stack is idle.
- Outside idle preference, the first system and first user message select a sticky backend. If that replica's in-flight requests exceed the per-replica average by more than `MARGIN` (default `1`), the router sends the request to the least-loaded replica. Requests without a chat key use least-loaded routing as well.
- `MAX_INFLIGHT` (default `64`) caps concurrent requests from upload through proxy completion. Requests over capacity receive `429` with `Retry-After: 1`. The router caps request bodies at 4 MiB. `/stats` reports active requests, rejections, and per-backend request, completion, error, and cancellation counts.
- `LOG_LEVEL` defaults to `WARNING`. `DEBUG` enables access logging.
- `ROUTER_POLICY` defaults to `requests`. The H4 `tokens`, `kv`, `prefix`, and `hybrid` settings are opt-in. Router stats and benchmark archives expose their load estimates and decision overhead.

## CPU-only tests

Run the tests from the repository root on Linux or in a Kaggle CPU notebook. They start temporary mock backends on loopback.

```bash
python -m pip install 'aiohttp>=3.9' uvloop
python -m unittest discover -s tests -v
```

Install CPU Torch, safetensors and NumPy to include the H7 checkpoint serialization test.

To try the HTTP endpoints manually, start two instances of `tools/mock_backend.py` with `--port 8001 --id 0` and `--port 8002 --id 1`, then run `python server/router.py`. Set `stream_options.include_usage` to `true` to request the final usage chunk.

## Benchmark runs

Start [the H8 FP16 TP2 notebook](notebooks/eighth_gpu_optimization.ipynb) to compare batching, n-gram width and T4 kernel options against H7.3. [H8 run order](docs/experiments/H8_optimization_plan.md) · [Verified H7 results](docs/experiments/H7_diagnostic_report.md)

Use [the H5 Kaggle notebook](notebooks/fifth_gpu_optimization.ipynb) for matched H4.7 comparisons, n-gram tuning, adaptive scheduling, and Quality-only or full evaluation. [H4 results](docs/experiments/H4_diagnostic_report.md) · [H5 plan](docs/experiments/H5_optimization_plan.md)

For H4, use [the advanced screening notebook](notebooks/fourth_gpu_optimization.ipynb). It supports same-scenario controls and full Quality plus all four scenarios for a finalist. See the [verified H3 diagnostics and scorer analysis](docs/experiments/H3_diagnostic_report.md) and [H4 execution plan](docs/experiments/H4_optimization_plan.md).

For H3, use [the optimization notebook](notebooks/third_gpu_optimization.ipynb). It starts with a full H2.1 validation and supports individual memory and concurrency screens. See [the seven-run H2 analysis](docs/experiments/H2_complete_analysis.md) and [H3 plan](docs/experiments/H3_optimization_plan.md).

For targeted S4 and S2 screening, use [the H2 Kaggle notebook](notebooks/second_gpu_diagnostics.ipynb) and [the diagnostics plan](docs/experiments/H2_diagnostics_plan.md). The archived repeat is documented in [H1 repeat results](docs/experiments/H1_repeat_results.md).

With the inference server running, use the same configuration as the launcher and pick a fresh experiment name. The organizer benchmarks need `aiohttp`, `transformers`, `pyarrow`, and `huggingface_hub`, plus access to the model tokenizer and pinned datasets in `organizers/contest.json`.

```bash
bash scripts/run_all.sh h1-awq
```

The runner uses `organizers/quality.py`, `organizers/loadgen.py`, `organizers/score.py`, and `organizers/baseline.json` by default. The path settings are in `configs/default.env`. `BASE_URL` defaults to the API origin from `PORTS`, for example `http://127.0.0.1:8000`. The organizer clients append `/v1/chat/completions`. Set `SCENARIOS=S3` for an unscaled single-scenario diagnostic with quality and GPU sampling.

| Step | CLI contract |
| --- | --- |
| Quality | `python organizers/quality.py --url http://127.0.0.1:8000 --out quality.json` |
| Load | `python organizers/loadgen.py --url http://127.0.0.1:8000 --scenarios S3,S1,S2,S4 --out run.json` |
| Score | `python organizers/score.py --baseline organizers/baseline.json --quality quality.json --run run.json` |

The organizer writes nominal durations in `run.json` and logs when each scenario starts and finishes. The runner timestamps those messages in `scenario_timing.json`. GPU averages use the earlier of the nominal window end and the observed finish, so an early S2 finish does not pull in idle time or S4 samples.

`${RESULTS_DIR:-results}/<experiment_name>/` contains the official `quality.json` and `run.json`, the score log, a copy of the published baseline, stage logs, the resolved `active.env`, and `git_commit.txt` when run from a Git checkout. The monitor polls GPU utilization and device memory used once a second into `gpu_util.csv`. `gpu_summary.txt` averages utilization in each scenario's start-inclusive, end-exclusive window and flags any GPU below 50% in S1, S2, or S4. A window without valid samples is shown as `NO SAMPLES`. [NVIDIA SMI reference](https://docs.nvidia.com/deploy/nvidia-smi/)
