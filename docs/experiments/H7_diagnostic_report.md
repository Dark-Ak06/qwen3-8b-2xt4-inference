# H7 precision results and FP16 TP2 control

Four December 4 diagnostic ZIPs passed CRC and SHA-256 verification. All four recorded the original nine organizer hashes, used the pinned Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, and ran on the same Tesla T4 pair at `bc42b3d6bc64bd98a7e2f14ab59856ff26ac8f08`. Their package freezes match. The FP16 TP2 full run used the original published baseline, seed 1 and unit scale for time and clients. [Archive manifest](../ARCHIVE_MANIFEST.csv) · [Comparison CSV](experiment_comparison.csv)

| Profile | Mode | GSM8K / CRUXEval / TriviaQA | Quality | KV tokens | Time to health | Minimum sampled free MiB |
|---|---|---:|---:|---:|---:|---:|
| H7.1 all-linear W8A8 | Quality only | 90 / 71 / 57 | 218/300 | 20,992 per replica | 600.7 s | 2,841 |
| H7.2 MLP-only W8A8 | Quality only | 92 / 74 / 54 | 220/300 | 10,752 per replica | 264.5 s | 2,831 |
| H7.3 FP16 TP2 K2 | Quality only | 94 / 78 / 56 | 228/300 | 55,296 shared | 243.2 s | 2,239 |
| H7.3 FP16 TP2 K2 | Full | 94 / 78 / 56 | 228/300 | 55,296 shared | 98.1 s | 1,425 |

Both W8A8 profiles selected CUTLASS INT8 and Triton attention. Both scored below the project screening threshold of 222/300. H7.3 reproduced 228/300 on two launches on the same pair. Its later full run reached health in 98.1 s with the package and model caches already available.

## Verified full run

The unchanged organizer scorer returned **+19.85127194**, printed as **+19.9** against the published baseline. The run had zero scoring errors, timeouts or retries. GPU utilization exceeded 99% on both cards in all four scenarios. [Organizer scorer](../../organizers/score.py)

| Scenario | Good requests | Goodput/min | TTFT p95 | TPOT p95 | Peak KV occupancy | Peak running / waiting | Accepted / drafted tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| S1 | 259 / 291 | 64.75 | 3.221 s | 161.0 ms | 39.75% | 32 / 1 | 24,652 / 98,654 (24.99%) |
| S2 | 32 / 64 | 3.20 | 275.186 s | 1,337.8 ms | 99.42% | 16 / 62 | 402 / 6,088 (6.60%) |
| S3 | 20 / 21 | 4.00 | 0.290 s | 34.5 ms | 1.74% | 1 / 0 | 2,764 / 15,984 (17.29%) |
| S4 | 115 / 137 | 57.50 | 1.065 s | 213.3 ms | 50.87% | 63 / 1 | 11,470 / 56,452 (20.32%) |

The engine-wide preemption counter stayed at zero in all 235 sampled records, including the final sample. Peak running and waiting counts are independently sampled maxima. Acceptance ratios use scenario-bracketed engine counters and can include work after the nominal score window. The direct TP2 service exposes one engine's counters for two ranks.

All in-window requests in S1, S3 and S4 cleared their latency gates. S2 finished all 64 requests within its score window, but only 32 cleared its 207-second E2E limit. Its median E2E was 209.265 s. One additional good S2 request, holding the other results and Quality fixed, would put the score at about +20.78. This is scorer sensitivity rather than a benchmark result.

## Launch evidence

The engine log confirms FP16, TP2, no quantization, a 40,960-token context, two speculative tokens with a 2–4 n-gram lookup window, and `TRITON_ATTN`. The TP group advertised `CUSTOM` followed by `PYNCCL` in its all-reduce dispatch list. That list identifies eligible backends in order. Per-operation dispatch was not sampled.

The old `active.env` captured benchmark-shell defaults. It recorded `MAX_MODEL_LEN=8192`, `MAX_NUM_SEQS=16` and two router backend URLs even though the launcher used the model's native context and a direct vLLM service on port 8000. The launch log shows no explicit batching or sequence limit. The pinned OpenAI server defaults for a T4 resolve to 2,048 batched tokens and 256 sequences. The engine's 2,048 scheduled-token warning corroborates the baseline scheduling budget. [Pinned default resolution](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L2847-L2911) · [Pinned scheduled-token resolution](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/vllm.py#L2101-L2126)
