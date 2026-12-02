# H2 analysis across seven screening runs

All seven distinct ZIPs passed CRC. The additional H2.2 S4 ZIP marked `(1)` is byte-identical to the other copy. Six files matched their supplied SHA-256 sidecars. H2.1 S2 had no sidecar in Downloads, so its SHA-256 is locally computed and its CRC and contents were verified independently. [Machine-readable evidence](H2_all_screening_metrics.json)

Each run was recomputed with the unchanged organizer's `scenario_stats` and matched the archived summary. All seven used seed 1 and unit time and client scales. All nine organizer hashes match in every bundle. H2.0 S4 and H2.1 S4 used one T4 pair and commit `bc05192`. The other five used another T4 pair and commit `eb89618`. Launch profiles and recorded core versions agree aside from the intended sequence and batch limits. Fine-grained differences across the two pairs need a matched rerun before causal attribution.

The measured setup was dual TP1 Qwen3-8B-AWQ with half activations, TRITON_ATTN and MarlinLinearKernel. The graph capture reported 2–4 s and 0.08–0.11 GiB per replica. The archives do not expose end-to-end compile overhead as a single measurement. Python 3.13.16, CUDA driver 580.178.04, vLLM 0.34.0, Torch 2.14.0, Triton 3.8.0 and Transformers 5.22.2 were consistent. The cold H2.0 and H2.2 startup runs each emitted a pre-install `wrapt` warning. All dependency checks passed after installation and the subsequent serving and benchmark logs were clean.

## Organizer latency and exact loss accounting

TTFT, TPOT and E2E percentiles use the organizer's successful in-window cohort and percentile convention. Each request is assigned to the first applicable bucket. After checking the completion deadline, S4 applies TTFT ≤3 s and TPOT ≤250 ms, while S2 applies E2E ≤207 s. All seven have zero errors and timeouts.

| Run | Good / total | Good/min | TTFT p50 / p95 (s) | TPOT p50 / p95 (s) | E2E p50 / p95 (s) | Outside window | In-window TTFT / TPOT / E2E misses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H2.0 S4 | 52/159 | 26.0 | 8.6973 / 25.3034 | 0.0809 / 0.0892 | 31.4506 / 53.4350 | 29 | 78 / 0 / 0 |
| H2.1 S2 | 29/64 | 2.9 | 142.5572 / 257.2652 | 1.5178 / 1.9661 | 231.3002 / 276.9309 | 0 | 0 / 0 / 35 |
| H2.1 S4 | 143/153 | 71.5 | 0.4722 / 1.3073 | 0.1186 / 0.1407 | 28.9788 / 57.2319 | 8 | 2 / 0 / 0 |
| H2.2 S2 | 26/64 | 2.6 | 141.7331 / 256.5968 | 1.5457 / 2.3256 | 228.5956 / 277.6943 | 0 | 0 / 0 / 38 |
| H2.2 S4 | 146/159 | 73.0 | 0.4542 / 1.1648 | 0.1173 / 0.1342 | 28.5302 / 56.1802 | 12 | 1 / 0 / 0 |
| H2.3 S2 | 29/64 | 2.9 | 141.9081 / 255.1903 | 1.3537 / 2.1953 | 221.4872 / 276.2627 | 0 | 0 / 0 / 35 |
| H2.3 S4 | 143/156 | 71.5 | 0.4582 / 1.0952 | 0.1203 / 0.1368 | 29.7133 / 56.8862 | 12 | 1 / 0 / 0 |

## Engine service and scheduling

Phase means pool histogram sum/count deltas over both replicas from the last pre-window scrape to the final post-drain scrape. Completion deltas match the original request counts. Gauge peaks come from in-scenario scrapes. Prefix hit percentages are token-hit ratios from counter deltas. Prompt/generation rates are computed from the first and last in-window counter samples and therefore approximate interval throughput. Router counts are attempts attributed by request start.

| Run | Queue / prefill / decode mean (s) | Running peak 0/1 | Waiting peak 0/1 | KV capacity 0/1 | Peak KV % 0/1 | Preemptions 0/1 |
| --- | --- | --- | --- | --- | --- | --- |
| H2.0 S4 | 10.615 / 0.402 / 21.901 | 16 / 16 | 17 / 16 | 44032 / 44032 | 20.67 / 18.92 | 0 / 0 |
| H2.1 S2 | 121.941 / 13.131 / 74.368 | 13 / 12 | 29 / 31 | 44032 / 44032 | 100.00 / 98.69 | 2 / 1 |
| H2.1 S4 | 0.049 / 0.460 / 30.321 | 32 / 32 | 1 / 0 | 44032 / 44032 | 34.50 / 33.04 | 0 / 0 |
| H2.2 S2 | 118.679 / 16.573 / 76.560 | 13 / 13 | 28 / 30 | 46080 / 46080 | 97.50 / 99.72 | 0 / 2 |
| H2.2 S4 | 0.027 / 0.432 / 29.840 | 32 / 31 | 1 / 0 | 43520 / 43520 | 35.35 / 32.84 | 0 / 0 |
| H2.3 S2 | 117.094 / 19.847 / 70.918 | 12 / 12 | 27 / 29 | 43008 / 43008 | 99.55 / 99.70 | 0 / 0 |
| H2.3 S4 | 0.022 / 0.432 / 30.321 | 32 / 32 | 0 / 0 | 44544 / 44544 | 33.81 / 32.66 | 0 / 0 |

The S2 preemption deltas are **3, 2 and 0** for H2.1, H2.2 and H2.3. The vLLM scheduler frees KV blocks, resets the computed-token count and requeues preempted requests. That establishes the recomputation path, but exact recomputed token counts cannot be recovered from these metrics. Cache-hit accounting and prompt-compute counters lack a recomputation breakdown. [Pinned scheduler code](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py)

## Throughput, cache locality and GPU headroom

GPU utilization and peak VRAM use the organizer scoring interval, clipped to the observed S2 finish. Headroom is physical total less the highest used-memory sample for each GPU. It does not bound transient graph or startup peaks.

| Run | Computed prompt tok/s 0/1 | Generated tok/s 0/1 | Prefix hit % 0/1 | Router dispatches 0/1 | GPU % 0/1 | Peak VRAM MiB 0/1 | Headroom MiB 0/1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H2.0 S4 | 144.7 / 164.2 | 172.9 / 180.4 | 47.70 / 51.07 | 74 / 85 | 98.33 / 98.33 | 12471 / 12473 | 2889 / 2887 |
| H2.1 S2 | 396.3 / 427.9 | 6.5 / 6.0 | 3.35 / 0.00 | 31 / 33 | 97.75 / 99.64 | 12649 / 12645 | 2711 / 2715 |
| H2.1 S4 | 155.1 / 159.4 | 178.9 / 187.7 | 46.32 / 52.39 | 72 / 81 | 97.73 / 97.50 | 12499 / 12557 | 2861 / 2803 |
| H2.2 S2 | 389.1 / 420.1 | 6.3 / 5.8 | 3.35 / 0.00 | 31 / 33 | 96.47 / 99.30 | 13309 / 13291 | 2051 / 2069 |
| H2.2 S4 | 160.4 / 162.0 | 181.7 / 186.2 | 45.73 / 52.38 | 75 / 84 | 98.33 / 98.33 | 12439 / 12441 | 2921 / 2919 |
| H2.3 S2 | 389.1 / 420.1 | 6.3 / 6.1 | 3.35 / 0.00 | 31 / 33 | 96.77 / 99.28 | 13307 / 13289 | 2053 / 2071 |
| H2.3 S4 | 152.7 / 164.3 | 181.1 / 178.7 | 49.63 / 49.30 | 77 / 79 | 99.17 / 98.33 | 12563 / 12587 | 2797 / 2773 |

## Findings and hypotheses

- **S2 is primarily a queue and KV admission problem.** Across the 32-sequence candidates, running peaked at 12–13, while waiting peaked at 27–31 per replica and KV reached 97.50–100%. Mean queue time stayed about 117–122 s, above mean decode (71–77 s) and prefill (13–20 s). Every S2 loss was the 207 s E2E cutoff. This supports buying more actual KV capacity before raising the sequence limit for S2. It does not show all queue pressure would disappear with a larger cache.
- **Larger batches alone did not improve S2.** Pooled mean prefill rose from about 13 s to about 20 s as the budget went from 2,048 to 8,192, while the available KV capacity varied by launch. The 8,192 run reclaimed some decode time and improved median E2E, but goodput remained 2.9/min. Keep the 2,048 budget fixed when testing memory.
- **S4 moved from queue bound toward decode and window drain.** The 16-sequence run missed 78 in-window TTFT targets. At 32, the in-window TTFT misses dropped to 1–2, and almost all remaining misses were outside-window completions. With 2,048 tokens the S4 per-request decode mean rose despite greatly improved queue time. Try 48/64 only if the observed occupancy and throughput support it. A small 1.5/min S4 gain at 4,096 is insufficient evidence of a robust advantage.
- **S2 routing was already balanced by count.** All three sent 31/33. Replica 1 had slightly longer average queues, while prefix hits differed 3.35%/0% across replicas. The archives lack per-request input token estimates joined to dispatch IDs, so they cannot establish token skew. Token-aware balancing is a separate experiment that must preserve cache affinity and test CPU overhead.
- **H2.1 is the first full-validation candidate.** It ties H2.3 on both screened goodputs, uses the smaller batch budget, and has lower S2 TPOT p95. H2.3 has the lower S2 median E2E and remains a credible alternate if the full run exposes a limitation. H2.2 leads S4 narrowly but trails S2. All results are isolated scenarios. No composite score or Quality is inferred.

See [H3 plan](H3_optimization_plan.md).
