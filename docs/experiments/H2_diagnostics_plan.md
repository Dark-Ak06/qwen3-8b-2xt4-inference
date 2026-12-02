# H2 diagnostics and experiment plan

Use [the Kaggle notebook](../../notebooks/second_gpu_diagnostics.ipynb) on two T4s with Internet enabled and an NVIDIA R580 or newer driver. Each selection starts a separate dual AWQ stack. The runner checks ports and GPU processes before startup, validates organizer files against their original Git blobs, uses the existing virtualenv fallback and installs `wrapt` and `pyarrow` in the isolated environment. It captures package versions and the Git commit alongside the launch arguments and profiling logs. The router retains its policy and emits opt-in, payload-free per-attempt events.

| Candidate | Max sequences | Max batched tokens | Screening |
|---|---:|---:|---|
| H2.0 | 16 | 2048 | S4, S2 |
| H2.1 | 32 | 2048 | S4 |
| H2.2 | 32 | 4096 | S4 |
| H2.3 | 32 | 8192 | S4 |
| H2.4 | 16 | 4096 | S2 |
| H2.5 | 16 | 8192 | S2 |

The budgets exceed the sequence limit and chunked prefill permits batched token limits below the 8,192 context length. The 32 sequence candidates increase runtime workspace and graph capture requirements. The 4,096 and 8,192 candidates increase the prefill work and buffers sized for one iteration. Previous utilization and free VRAM do not establish that any new candidate fits. Every candidate must pass vLLM's startup profiling, health, and a 512 MiB per-card post-start headroom check before benchmarking. Capture capacity and kernel selection from each launcher log. Stop a candidate that fails initialization or produces unstable memory behavior. [vLLM 0.34.0 scheduler flags](https://docs.vllm.ai/en/v0.34.0/cli/serve/#schedulerconfig)

## Metrics and correlation

- Every five seconds the collector scrapes each replica's raw `/metrics` text and writes a structured sample with metric names and labels. Align records using Unix timestamps and the original load generator's scenario markers. Keep scrape failures explicit. The one-second GPU sampler records device utilization and VRAM from the real workload.
- Queue depth uses `vllm:num_requests_running`, `vllm:num_requests_waiting`, and `vllm:num_requests_waiting_by_reason`. KV pressure uses `vllm:kv_cache_usage_perc` as a fraction and the startup log for KV token capacity. Compute local prefix hits from the interval deltas of `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`. Mark windows with zero queries as unavailable.
- Throughput uses per-replica counter deltas for `vllm:generation_tokens_total` and the `source="local_compute"` series of `vllm:prompt_tokens_by_source_total`. Use `vllm:num_preemptions_total` and `vllm:request_num_preemptions` for preemptions. The recorded metrics do not expose a dedicated recomputed-token series. Local compute and request prefill KV signals provide context, and preemption counts cannot quantify recomputed tokens.
- Queue, prefill and decode time use the `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, and `vllm:request_decode_time_seconds` histograms. TTFT, TPOT and E2E use `vllm:time_to_first_token_seconds`, `vllm:request_time_per_output_token_seconds`, and `vllm:e2e_request_latency_seconds`. Subtract cumulative histograms between snapshots before comparing windows. The official JSON independently records latency, error and timeout outcomes.
- Router events track ID, upstream response ID when available, dispatch, outcome, first SSE content, and selection reason. Aggregate attempts by scenario window and replica. Sticky-hit counts describe routing decisions and are distinct from vLLM prefix-cache hits. The router immediately dispatches or rejects rather than maintaining an explicit queue. Upload and routing time are recorded separately from upstream queue time. Engine histograms are aggregate and cannot be joined by request ID. Reports may contain a null TTFT if no content event arrived. [vLLM 0.34.0 metrics](https://docs.vllm.ai/en/v0.34.0/usage/metrics/)

## Screening, validation and time budget

1. Run H2.0 on S4 and S2. For separate archives select each scenario independently. For one control archive set `SCENARIO=None`. The runner executes one organizer scenario at a time and drains queues between them.
2. Run H2.1 on S4. Advance to H2.2 and optionally H2.3 only while S4 TTFT and goodput improve and TPOT, errors, and memory remain acceptable.
3. Run H2.4 on S2, then H2.5 only if the prefill result supports a larger batch budget. Compare the three phase histograms and KV pressure as well as E2E and goodput.
4. Use full validation on one promising candidate. It runs the official workload with every scenario in official order and public Quality. Require the published score of at least +20 (target +30), Quality at least 74% as a project target, the applicable official quality floor, and both GPUs above the utilization minimum in S1/S2/S4. Use the FP16 TP2 organizer option as fallback. The repeat FP16 figures are a historical comparison and cannot substitute for a new same-session baseline if the organizer requires one for final evaluation.

Budget about 4–6 minutes for a warm S4 candidate and 7–14 minutes for a warm S2 candidate, including restart and data preparation. The observed S2 batch finished in 4.65 minutes, with a nominal 10-minute window. An H2.0 run covering both scenarios on one stack is roughly 8–16 minutes. Budget 23–30 minutes for full validation and reserve roughly 42–66 minutes total for control, H2.1, H2.4 and one full run. Allow extra time for cold downloads, optional candidates and failed startup probes. These estimates come from the repeat, before new batch limits and instrumentation have been measured.

Every selection writes a distinct output directory, diagnostic report, JSON, comparison CSV, and a CRC-checked ZIP with SHA-256 sidecar. Download each bundle and its sidecar before ending the session. Archive input allowlisting excludes environments and weights. Common token shapes and signed URL credentials are redacted in ZIP copies. Keep raw directories local to the Kaggle session.
