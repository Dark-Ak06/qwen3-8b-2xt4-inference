# H8 FP16 TP2 experiments

Run [the H8 Kaggle notebook](../../notebooks/eighth_gpu_optimization.ipynb) on **GPU T4 ×2** with Internet enabled. Keep the same physical pair, vLLM 0.34.0 package constraints and weight revision throughout a comparison. The December 5 deadline puts the batching and speculative-width screens first.

## Control and priorities

The frozen H7.3 full run scored **+19.85127** against the published baseline, with **228/300 Quality** and S1–S4 goodput of **64.75 / 3.20 / 4.00 / 57.50** good requests per minute. The run had zero errors and zero preemptions. S2's median end-to-end latency was **209.27 s** against a **207 s** cutoff. One more good S2 request would put the score near **+20.78**, holding all other results fixed. This is a sensitivity calculation. Establish a repeatable margin on the full benchmark. [Verified H7 results](H7_diagnostic_report.md)

H7.3 uses the organizer's FP16 TP2 settings plus request-local n-gram with two draft tokens and lookup bounds 2–4. With speculation enabled, vLLM reported a scheduled-token budget of **2,048**. The control retains its original arguments and lets vLLM resolve the batched-token limit. [H7.3 profile](../../configs/experiments/H7.3.json)

| Profile | One change from H7.3 | Standalone screens |
|---|---|---|
| H8.1 | `max_num_batched_tokens=4096` | S2, S1, S4 |
| H8.2 | `max_num_batched_tokens=8192` | S2, S1, S4 |
| H8.3 | One speculative token | S3 |
| H8.4 | Three speculative tokens | S3 |
| H8.5a | `FLEX_ATTENTION` attention backend | S2 first, then loaded checks for a winner |
| H8.5b | FlashInfer PCIe IPC TP communication via `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` with the usual fallbacks | S3 first, then loaded checks for a winner |

## Exact run order

Select `MODE = "screen"` and set `SCENARIO` to the listed scenario for each attempt. Each screen starts a fresh engine. The notebook passes the H8 control selection to the unchanged H7.3 profile.

| Step | Scenario | Run in this order |
|---:|---|---|
| 1 | S2 | **H8.1 → H7.3 → H8.2** |
| 2 | S1 | **H7.3 → H8.1 → H8.2** |
| 3 | S4 | **H7.3 → H8.1 → H8.2** |
| 4 | S3 | **H7.3 → H8.3 → H8.4** |
| 5 | S2, then S3 | **H8.5a on S2 → H8.5b on S3** |

Skip subsequent screens for an arm that fails startup or correctness. Reuse a completed matched control from the same pair and commit. Keep the kernel arms separate so an observed change can be attributed to the relevant backend. When a kernel materially improves its first screen, check S1 and S4 on that arm before promotion. Use the standalone results to choose a finalist and keep the exact profile fixed through Quality and full mode.

## Launch and measurements

- Verify the explicit batch override or speculative width recorded in `launch/ready.json`. Preserve raw logs and inspect the effective scheduling budget with speculation enabled. `benchmark/*/active.env` records the benchmark environment and uses observed serving fields where available.
- Compare KV capacity at readiness, preemptions over each measured scenario, startup seconds, goodput, errors, and both cards' utilization and memory. Counter deltas use observed scenario markers. The scorer uses its fixed goodput windows. Compare speculative acceptance, accepted tokens per draft and S3 latency together. A change in acceptance alone cannot establish a throughput improvement. Preserve missing or partial counter coverage as recorded.
- H7.3 advertised `TRITON_ATTN` and `FLEX_ATTENTION` and selected `TRITON_ATTN` on T4. H8.5a requires the worker to select `FLEX_ATTENTION` and complete the real workload. H7.3's communication dispatch list was `CUSTOM`, then `PYNCCL`. H8.5b requires successful FlashInfer PCIe IPC initialization and a TP dispatch list with `FLASHINFER_PCIE_IPC` first. The pinned FlashInfer JIT code supports SM75 and the pinned vLLM wrapper accepts same-node TP2 with FP16. GPU topology and kernel dispatch still need Kaggle proof. [H7 worker logs and capacity](H7_diagnostic_report.md) · [vLLM attention support](https://docs.vllm.ai/en/v0.34.0/design/attention_backends/) · [vLLM FlashInfer wrapper](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py) · [FlashInfer JIT](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/comm.py)

## Promotion

Run Quality-only on the strongest candidate with `SCENARIO = None`. At **222/300** or higher, run `MODE = "full"` on the same profile and commit. Full mode runs Quality, then **S3 → S1 → S2 → S4** with unchanged organizer inputs and one serving configuration. A profile's standalone screen list does not restrict the full sequence. Preserve both-GPU utilization of at least 50% in S1, S2 and S4, at least 768 MiB physical headroom per GPU, request correctness and the cold startup limit. Confirm Quality and performance again in a clean session where available. Combine separate wins only in an explicitly measured profile followed by a new full run.

Download diagnostic ZIPs, SHA-256 sidecars and the merged CSV from `/kaggle/working/h8_diagnostics`. Use `RECOVERY_SOURCES` to recover saved evidence without repeating completed screens. [Organizer rules](../../organizers/README.md) · [Project constraints](../../AGENTS.md)
