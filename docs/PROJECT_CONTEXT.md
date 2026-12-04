# Project context

This repository builds an OpenAI-compatible Qwen3-8B inference stack for a two-T4 Kaggle competition. The goal is the highest reproducible official score subject to Quality, startup, utilization, and rule compliance. [Current results](CURRENT_STATE.md) · [Next experiments](ROADMAP.md)

## Architecture and hardware

- The normal path starts an aiohttp and uvloop router at port 8000 and two independent vLLM OpenAI replicas at 8001/8002, each on one physical GPU. The server model name is `qwen3-8b`. The demonstrated INT4 stack uses AWQ, FP16 activations and KV, Marlin linear kernels, `TRITON_ATTN`, chunked prefill and prefix caching. The direct FP16 TP2 reference uses the unchanged organizer launcher.
- Router endpoints are `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`, and `GET /stats`. The default policy uses idle preference, first-system/first-user affinity and a load guard, then least loaded. It forwards bodies and raw SSE bytes, including usage, applies downstream backpressure, cancels upstream on disconnect, and retries only connector failures before sending. Health requires all configured replicas. The default admission ceiling is 64 active requests. Diagnostics can enable event logging and routing timing.
- Experimental policies `tokens`, `kv`, `prefix`, and `hybrid` are opt-in. `ROUTER_ADAPTIVE=1` uses recent runtime pressure and estimated token reservations with a four-request FIFO, up to 150 ms wait, and bounded spill into available hard slots. `ROUTER_ESTIMATOR=v2` is an opt-in approximate estimate that preserves requested output reservations separately. Default policy `requests`, estimator `legacy`, and adaptive off preserve historical behavior.
- The measured Kaggle image ran Linux, Python 3.13.16, driver 580.178.04 with CUDA 13.0, two SM75 T4s with 15,360 MiB each, and four available vCPUs. Shared CPU time, per-card VRAM, and PCIe collectives matter. Qwen3-8B FP16 KV payload is about 144 KiB per token per TP1 replica, or 72 KiB per token per TP2 rank, before runtime overhead. KV capacity changes with startup profiling and compilation. H6 checks at least 768 MiB sampled free VRAM per card at readiness and during evaluation.

## Model revisions and runtime

| Role | Pinned artifact | Evidence |
|---|---|---|
| Public FP16 TP2 control | `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218` | Stock organizer launcher, half activations, TP2. H1 measured on T4. |
| Default and historical INT4 runs | `Qwen/Qwen3-8B-AWQ` at `4da05a8edb55c6046cce958586c33b61da07bb79` | INT4 G128 AWQ, Marlin, FP16, `TRITON_ATTN`, measured on T4. |
| H6.6 GPTQ W4A16 | `jy395/Qwen3-8B-gptq-w4a16-c1` at `27631508be0beaa85aeb83af4f45e407cfc7e701` | Apache-2.0 public artifact, WikiText-2 calibration documented by publisher, symmetric G128 compressed-tensors. Metadata and tokenizer/template checked. H6.6 used Marlin on both T4s and scored 212/300. |

The versioned stack is vLLM **0.34.0**, Torch **2.14.0**, Triton **3.8.0**, Transformers **5.22.2**, and compressed-tensors **0.17.0** in verified H4.7/H5 package freezes. Launcher dependencies include aiohttp and uvloop, Hugging Face Hub for public checkpoint resolution, and pyarrow for original evaluator data. The bootstrap adds wrapt where the Kaggle environment needs it. The complete 201 archived version pins live in [the H4.7 constraints](../configs/locks/h4.7.txt). They constrain package installs, while wheel hashes, the Kaggle image and the organizer load generator's resolved base tokenizer revision remain outside the lock. [Frozen H4.7 launch](experiments/H4.7_reference.json) · [Version and backend evidence](experiments/H6_quality_and_runtime.md)

## Repository map

| Path | Responsibility |
|---|---|
| `organizers/` | Nine immutable original benchmark, scoring, configuration and launcher files. |
| `server/router.py` | Router, request accounting and experimental policies. |
| `configs/default.env`, `configs/experiments/`, `configs/locks/` | Production defaults, named controlled profiles, archived package pins. Production default AWQ is 16 sequences, 2,048 batched tokens, 8,192 context and 0.90 memory target, with speculation off. |
| `scripts/start.sh`, `scripts/checkpoint.py` | Start and validate serving, resolve and validate pinned weights. |
| `scripts/run_all.sh`, `scripts/gpu_monitor.py` | Launch the original evaluators, timestamp scenario windows, record real GPU use and memory. |
| `scripts/h2_experiment.py`, `scripts/h2_metrics.py` | Shared H2–H8 runner, telemetry, startup verification, cleanup, ZIP and SHA-256 export. |
| `scripts/notebook_venv.py`, `scripts/experiment_history.py` | Verify reusable environments with a virtualenv fallback for missing ensurepip. Recover and merge diagnostics by attempt and scenario. |
| `notebooks/`, `tests/`, `tools/` | Kaggle stages, Linux CPU suite, mock backend. `eighth_gpu_optimization.ipynb` is the active notebook. |
| `docs/experiments/`, `results/` | Detailed reports and tracked aggregates. Run outputs under `results/` are ignored. |

## Exact scoring and gates

For scenario $i$, let $G_i = 60 n_i / T_i$ with $n_i$ good requests and nominal window $T_i$ seconds. A good request has status `ok`, finishes at or before the window end, and meets every listed threshold. The load generator supplies temperature 0, thinking off, a required completion budget, and `ignore_eos=true`. It treats a returned usage count below the requested count as a short-answer error. Preserve the specified exact generation contract.

$$
\mathrm{Score} = \max\left(0,\ 100\left[Q(1-E)\prod_{i\in\{S1,S2,S3,S4\}}
\left(\max(G_i/B_i,0.1)\right)^{w_i}-1\right]\right).
$$

| Scenario | Window | SLO | Weight | Published $B_i$ | Goodput ratio floor as good/min |
|---|---:|---|---:|---:|---:|
| S1 | 240 s | TTFT ≤5 s, TPOT ≤200 ms | 0.35 | 54.5 | 5.45 |
| S2 | 600 s | E2E ≤207 s | 0.25 | 3.3 | 0.33 |
| S3 | 300 s | TTFT ≤1 s, TPOT ≤100 ms | 0.20 | 2.2 | 0.22 |
| S4 | 120 s | TTFT ≤3 s, TPOT ≤250 ms | 0.20 | 55.0 | 5.50 |

- $Q=1$ when candidate accuracy is at least baseline accuracy minus **0.03** and $Q=0$ otherwise. Public baseline accuracy is 226/300, making the public gate 217/300. The published-baseline score qualifies at **+20**. The scorer can produce a number with missing Quality or incomplete scenarios. Such a result is diagnostic only. A same-session baseline with zero goodput in any required scenario gives an undefined ratio.
- $E$ is the number of statuses other than `ok` and `timeout`, divided by all requests across scenarios. 5xx, other non-retryable HTTP errors, broken SSE, 30 s post-first-token stalls, short responses, and missing usage can incur errors. A terminal timeout loses goodput without being a scoring error. The client retries 429 with `Retry-After`. TTFT starts from the first attempt. A late `ok` response loses goodput.
- The formula has a zero score floor, a 0.1 ratio floor, and no explicit upper score or per-scenario ratio cap. S2 has 64 offered requests, a hard 6.4 good/min maximum. S3 uses a single serial client with 512 output tokens/request and no fixed upper request count. S1 and S4 are time and concurrency bounded.
- Run public Quality, then S3, S1, S2, S4 without restarts or cache resets. Use full durations and client counts. Public regression runs use Quality's 300 items. Organizers use three clean sessions with hidden prompts, lengths and seeds, per-session FP16 baselines, and the median score. Hidden Quality uses 1,000 tasks and the same 3-percentage-point rule.
- The project tracks ≥50% average utilization on each card in S1, S2 and S4, with one GPU allowed idle in S3. `gpu_monitor.py` samples roughly once per second and averages over the observed active interval capped at the nominal window end. The scoring denominator stays the full nominal window. Verify organizer alignment if near the utilization threshold. Cold anonymous startup must fit the contest's 15-minute submission budget. [Organizer rules](../organizers/README.md) · [Contest config](../organizers/contest.json) · [Scorer](../organizers/score.py) · [Baseline](../organizers/baseline.json) · [Startup and utilization audit](pre_gpu_audit.md)

## Reference profiles and limits

H4.7 is the historical leader, H5.7 is a performance-only candidate, H2.1 is the non-speculative INT4 performance control, and stock FP16 TP2 is the Quality anchor and fallback. H6.1 matches H4.0 and isolates removing speculation from H4.7. H7.3 is the matched FP16 TP2 plus n-gram K2 control for H8. [H7 results](experiments/H7_diagnostic_report.md) · [H8 plan](experiments/H8_optimization_plan.md)

S2 has long prompts and high KV occupancy despite active sequences well below the static 32 cap. GPU activity is high and the queue dominates E2E. The archives lack hardware bandwidth counters and cannot isolate decode contention from kernel scheduling. Expanded KV alone and a global cap 10 both had negative effects. Quality instability remains unresolved. T4 lacks native BF16 and FP8, FlashAttention-2's standard path and batch-invariant serving support. Alternative loaders, attention, compressed KV and drafts need pinned capability, allocation, provenance and Quality evidence. [Quality and hardware limits](experiments/H6_quality_and_runtime.md)

## Organizer integrity and raw archive storage

The nine originals were introduced by `5f82e727f558b9f97732a9e29a6424053e3305b7`. The contents of the local organizer source ZIP `archive.zip`, the tracked files and the available diagnostic organizer inventories match. Run the verifier from the repository root to compute the expected SHA-256 values.

```bash
python -c "from scripts.h2_experiment import verify_organizers; import json; print(json.dumps(verify_organizers(), indent=2))"
```

The indexed files were observed in Windows Downloads. The location column uses `%USERPROFILE%` for the local account. Raw artifacts are external to Git, and the index distinguishes copies and locally computed hashes. Diagnostic aggregates are available in this repository. [Archive manifest](ARCHIVE_MANIFEST.csv) · [Experiment history](EXPERIMENT_HISTORY.md)

Run the CPU suite from the repository root on Linux or in a Kaggle CPU notebook with an isolated Python environment. It uses loopback mocks and does not need models or a GPU.

```bash
python -m pip install 'aiohttp>=3.9' uvloop
python -m unittest discover -s tests -v
for script in scripts/*.sh; do bash -n "$script" || exit; done
```
