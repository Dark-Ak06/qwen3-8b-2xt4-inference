# H2 S4 screening results

**H2.1 is the leading screening candidate.** Increasing max sequences from 16 to 32 at the same 2,048-token batch budget raised S4 goodput by **175.0%** and cut TTFT p95 by **94.8%**. TPOT p95 rose by **57.8%**, a trade-off to track in the next run. These archives contain only S4. Quality, overall score and performance in the other scenarios remain unmeasured for these configurations.

## Provenance and checks

Both ZIPs passed CRC and matched their supplied SHA-256 sidecars. The raw S4 records were evaluated with the unchanged organizer's `scenario_stats`. GPU averages use the 120-second scoring window. Scheduler maxima use raw Prometheus scrapes inside the observed scenario interval, including the drain. The raw metrics also matched the archived structured samples. Both archives recorded the original nine organizer digests and commit `bc05192cbe40f6ee988073819e87303e62a7a148`.

| Attempt | Bytes | SHA-256 |
|---|---:|---|
| H2.0-20261202T111724Z-5319c57d | 518,569 | `9fb9ec1a51f25235148604350c86836e3ab8ab22ca22dbc48865f071849731b9` |
| H2.1-20261202T113907Z-4b1345ac | 471,860 | `56d2a33ba5460d7759a18008d3d53e094304e9c91746eadfa45de48e585c1075` |

The launch profiles confirm 16 versus 32 max sequences, 2,048 max batched tokens, 8,192 context and 44,032 KV tokens per replica. Both ran the same pinned AWQ model with FP16 activations, TRITON_ATTN, chunked prefill, prefix caching and a 0.90 memory target. Seed and load scales were identical. Both archives record the same two 15,360 MiB Tesla T4s, driver 580.178.04, Python 3.13.16, and identical package inventories including vLLM 0.34.0 and Torch 2.14.0.

## Measured S4 comparison

| Metric | H2.0 | H2.1 |
|---|---:|---:|
| Requests / completed in window / good | 159 / 130 / 52 | 153 / 145 / 143 |
| Goodput per minute | 26.0 | 71.5 |
| TTFT p95 | 25.3034 s | 1.3073 s |
| TPOT p95 | 89.16 ms | 140.70 ms |
| E2E p50 / p95 | 31.4506 / 53.4350 s | 28.9788 / 57.2319 s |
| Peak running, replicas 0 / 1 | 16 / 16 | 32 / 32 |
| Peak waiting, replicas 0 / 1 | 17 / 16 | 1 / 0 |
| Peak sampled KV, replicas 0 / 1 | 20.67% / 18.92% | 34.50% / 33.04% |
| vLLM preemption counter change | 0 / 0 | 0 / 0 |
| Errors / timeouts / 429 retries | 0 / 0 / 0 | 0 / 0 / 0 |
| Router attempts, replicas 0 / 1 | 74 / 85 | 72 / 81 |
| GPU utilization, 120 samples per GPU | 98.33% / 98.33% | 97.73% / 97.50% |
| Peak VRAM | 12,471 / 12,473 MiB | 12,499 / 12,557 MiB |
| Time to readiness | 412.5 s, cold setup | 114.4 s, reused environment |

H2.1's engine log also reports **35.2% KV on replica 0 at 11:42:42 UTC** within S4. The 34.5% figure is the maximum at Prometheus scrape times. Both sources sample periodically. Use the source labels when comparing these peaks.

Histogram sum and count deltas between pre-load and post-drain scrapes cover 159 and 153 engine completions respectively. Pooled mean queue time fell from **10.61 s to 0.049 s**, mean prefill time rose from **0.402 s to 0.460 s**, and mean decode time rose from **21.90 s to 30.32 s**. These engine means include completions during the drain. They support sequence admission as the S4 bottleneck at 16 sequences. At 32 sequences, decode latency, E2E tails, and sustained throughput warrant attention even though TPOT p95 remains under S4's 250 ms threshold.

## S2 evidence and next analysis

The latest archives contain no S2 request records or S2 phase metrics. The prior H1 repeat remains a historical reference. Its dual AWQ run had S2 queue peaks of **28/30**, where running peaked at **14/14** and KV at **99.1%/99.6%**, based on engine logs. Mean sampled computed-prompt throughput was **382/413 tok/s**, alongside **6.2/5.5 generated tok/s**. No preemption or recomputation event appears in those logs. The old run lacks counters to verify an exact zero.

Historical dual AWQ S2 TTFT p50 was **140.64 s** versus **142.43 s** for FP16. E2E p50 was **233.58 s** versus **192.44 s**. The median per-request time remaining after the first token, computed as `E2E - TTFT` for the 64 successful requests per run, was **80.38 s** versus **43.99 s**. That interval includes client-visible streaming and completion overhead. The historical logs cannot split engine queue time from prefill time or isolate engine decode time. Collect those phase histograms directly for H2.1 and H2.2 S2. Compare per-replica queue, prefill and decode deltas through drain alongside KV peaks, preemption deltas, and local prompt tokens per second over the active interval. Record scrape coverage and compare E2E against the **207 s** organizer threshold.

## Dependency check

H2.0 logged a missing `wrapt` warning once during the initial dependency installation, then installed `wrapt==2.5.2`. The warning was absent from its subsequent launch and benchmark logs and from the entire H2.1 archive. Both package inventories contain `wrapt==2.5.2` and both `pip check` logs report clean dependencies. A clean Kaggle environment may still emit the one-time warning before `wrapt` finishes installing.
