# H2 diagnostics and experiment plan

Use [the Kaggle notebook](../../notebooks/second_gpu_diagnostics.ipynb) on two T4s with Internet enabled and an NVIDIA R580 or newer driver. Each selection starts a separate dual AWQ stack. The runner checks ports and GPU processes before startup, validates organizer files against their original Git blobs, uses the existing virtualenv fallback and installs `wrapt` and `pyarrow` in the isolated environment. It captures package versions and the Git commit alongside the launch arguments and profiling logs. The router retains its policy and emits opt-in, payload-free per-attempt events.

| Candidate | Max sequences | Max batched tokens | Enabled | Status |
|---|---:|---:|---|---|
| H2.0 | 16 | 2048 | S4, S2 | S4 control complete at 26.0/min. S2 available as a control. |
| H2.1 | 32 | 2048 | S4, S2 | S4 leader at 71.5/min. Establish the 32-sequence S2 reference. |
| H2.2 | 32 | 4096 | S4, S2 | Next batch-budget candidate. |
| H2.3 | 32 | 8192 | S4, S2 | Optional escalation based on earlier measurements. |
| H2.4 | 16 | 4096 | S2 | Optional concurrency control at the matched batch budget. |
| H2.5 | 16 | 8192 | S2 | Optional concurrency control at the matched batch budget. |

See the [verified S4 results](H2_screening_results.md) and [comparison CSV](experiment_comparison.csv). The production defaults remain 16 sequences and 2,048 batched tokens.

The budgets exceed the sequence limit and chunked prefill permits batched token limits below the 8,192 context length. The 32 sequence candidates increase runtime workspace and graph capture requirements. The 4,096 and 8,192 candidates increase the prefill work and buffers sized for one iteration. Previous utilization and free VRAM do not establish that any new candidate fits. Every candidate must pass vLLM's startup profiling, health, and a 512 MiB per-card post-start headroom check before benchmarking. Capture capacity and kernel selection from each launcher log. Stop a candidate that fails initialization or produces unstable memory behavior. [vLLM 0.34.0 scheduler flags](https://docs.vllm.ai/en/v0.34.0/cli/serve/#schedulerconfig)

## Metrics and correlation

- Every five seconds the collector scrapes each replica's raw `/metrics` text and writes a structured sample with metric names and labels. Align records using Unix timestamps and the original load generator's scenario markers. Keep scrape failures explicit. The one-second GPU sampler records device utilization and VRAM from the real workload.
- Queue depth uses `vllm:num_requests_running`, `vllm:num_requests_waiting`, and `vllm:num_requests_waiting_by_reason`. KV pressure uses `vllm:kv_cache_usage_perc` as a fraction and the startup log for KV token capacity. Compute local prefix hits from the interval deltas of `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`. Mark windows with zero queries as unavailable.
- Throughput uses per-replica counter deltas for `vllm:generation_tokens_total` and the `source="local_compute"` series of `vllm:prompt_tokens_by_source_total`. Use `vllm:num_preemptions_total` and `vllm:request_num_preemptions` for preemptions. The recorded metrics do not expose a dedicated recomputed-token series. Local compute and request prefill KV signals provide context, and preemption counts cannot quantify recomputed tokens.
- Queue, prefill and decode time use the `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, and `vllm:request_decode_time_seconds` histograms. TTFT, TPOT and E2E use `vllm:time_to_first_token_seconds`, `vllm:request_time_per_output_token_seconds`, and `vllm:e2e_request_latency_seconds`. Subtract cumulative histograms between snapshots before comparing windows. The official JSON independently records latency, error and timeout outcomes.
- Router events track ID, upstream response ID when available, dispatch, outcome, first SSE content, and selection reason. Aggregate attempts by scenario window and replica. Sticky-hit counts describe routing decisions and are distinct from vLLM prefix-cache hits. The router immediately dispatches or rejects rather than maintaining an explicit queue. Upload and routing time are recorded separately from upstream queue time. Engine histograms are aggregate and cannot be joined by request ID. Reports may contain a null TTFT if no content event arrived. [vLLM 0.34.0 metrics](https://docs.vllm.ai/en/v0.34.0/usage/metrics/)

## Screening, validation and time budget

1. Run **H2.2 on S4** and compare against the saved H2.1 S4 run. Check whether the larger budget improves goodput without losing the queue-time gain or making the TPOT trade-off worse.
2. Run **H2.1 on S2** to establish how the leading S4 candidate handles the full S2 workload.
3. Run **H2.2 on S2**. Compare it with H2.1 to isolate the effect of the batch budget at 32 sequences.
4. Try **H2.3 on S2** only if the 4,096-token run improves prefill service or goodput and leaves headroom without worsening decode latency, KV pressure, timeouts, or preemptions. Reuse the completed S4 runs. Keep H2.0, H2.4, and H2.5 for controlled S2 comparisons if results indicate a concurrency and memory interaction.
5. Pick one configuration using both scenarios. Set `SCENARIO=None` and `FULL_VALIDATION=True` in the same notebook. This runs public Quality and every scenario in official order. Use +20 as the qualification floor, 74% as the project Quality target, and check the applicable official quality floor and per-GPU utilization in S1/S2/S4. Keep the organizer's FP16 TP2 reference as the validated fallback. Historical FP16 results are useful context when a fresh same-session baseline is required for final evaluation.

Continue after a qualifying run while measurements identify a material gain worth the remaining GPU budget. Use the best fully validated configuration as a fallback before testing further changes. Promote an improvement only after a complete run with that same configuration confirms the gain and the Quality and utilization gates. Keep each attempt and its launch settings separate.

Budget about 4–6 minutes for H2.2 S4 and 7–14 minutes for each warm S2 run, including restart and data preparation. The historical S2 batch finished in 4.65 minutes with a nominal 10-minute window. Budget 23–30 minutes for full validation. The three required screens plus one full run total roughly 41–64 minutes. Optional H2.3 S2 adds 7–14 minutes. Allow extra time for cold downloads and failed profiling. The archived H2 startups took 412.5 s and 114.4 s on cold and reused environments respectively, and the larger batch limits still need profiling.

Every selection writes a distinct output directory, diagnostic report, JSON, comparison CSV, and a CRC-checked ZIP with SHA-256 sidecar. Download each bundle and its sidecar before ending the session. Archive input allowlisting excludes environments and weights. Common token shapes and signed URL credentials are redacted in ZIP copies. Keep raw directories local to the Kaggle session.
