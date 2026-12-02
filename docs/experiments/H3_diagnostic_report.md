# H3 diagnostics and scorer sensitivity

## Archive verification

All three new archives passed ZIP CRC. I ran the unchanged organizer scorer on the full stack and matched each scenario's recomputed statistics to its archived summary. The H3.3 duplicate is byte-identical. All three record commit 76feb203a0c637a5e5b4720d1e862d17e32c213d, the same pair of physical SM75 Tesla T4s, seed 1, unit time and client scales, and all nine organizer SHA-256 values. The embedded baselines match the repository original. H2.1 full runs Quality and S3, S1, S2, S4 in sequence on one pair of engines. The screens launch fresh engines and differ in cache history. The earlier isolated H2.1 controls also used different T4 pairs and repository commits.

| Archive | SHA-256 | Verified against |
|---|---|---|
| H2.1-20261202T161043Z-450592a5.zip | f1d9142a010590d367a6097a2b0fa20ee918dc8b2c2fdd8542013c7c04df9e18 | Sidecar and CRC |
| H3.3-20261202T164119Z-1150fe66.zip | a0b65ff1e21f59e18f88b2ff480781783fbab2bf9e7ee74851efcc0e6c464d10 | Sidecar and CRC |
| H3.1-20261202T165005Z-6d30df4b.zip | 9b49658b8ed2b326df7b47847cc83132bce9d2e426d54143610c84f9339f19bc | Locally computed SHA-256 and CRC. No sidecar available. |

## Official scorer and qualification

For scenario $i$, $G_i=60n_i/T_i$, where $n_i$ counts successful in-window requests meeting every SLO and $T_i$ is the fixed window in seconds. Loadgen records completion-token counts from usage and treats answers below the requested output count and answers without usage as errors. Every recorded output length matched its request exactly here. Latency percentiles summarize in-window successful requests, including any that fail an SLO. Latency enters the score through the good-request decision.

With baseline goodput $B_i$, quality gate $Q$ and request error fraction $E$, the scorer computes

$$
\mathrm{Score}=\max\left(0,\ 100\left[Q(1-E)\prod_{i=1}^{4}\max(G_i/B_i,0.1)^{w_i}-1\right]\right).
$$

| Scenario | Weight | Window (s) | Required latency | Published baseline (good/min) | Ratio floor (good/min) |
|---|---:|---:|---|---:|---:|
| S1 | .35 | 240 | TTFT ≤5 s and TPOT ≤200 ms | 54.5 | 5.45 |
| S2 | .25 | 600 | E2E ≤207 s | 3.3 | 0.33 |
| S3 | .20 | 300 | TTFT ≤1 s and TPOT ≤100 ms | 2.2 | 0.22 |
| S4 | .20 | 120 | TTFT ≤3 s and TPOT ≤250 ms | 55.0 | 5.50 |

The score has a zero lower clamp, a per-scenario ratio floor of 0.1, and no explicit upper cap. Scenario windows and available work bound the good counts. S2, for example, offers 64 requests and a maximum of 6.4 good/min. $E$ counts all requests with statuses other than `ok` and `timeout`, divided by all requests. HTTP errors, post-first-token stalls, short answers, missing usage and client-observed failures lower the entire product. Loadgen retries a 429 after `Retry-After`, clamped to 1–5 seconds. Retry time stays in the latency starting at the first attempt. A deadline timeout or a successful late completion loses goodput without increasing $E$.

With baseline Quality present, $Q=1$ when candidate accuracy is at least baseline accuracy minus .03 and $Q=0$ otherwise. The scorer defaults to $Q=1$ when the Quality file or baseline accuracy is missing. Those cases cannot establish the gate. It also prints a number for missing scenarios and warns that it is incomparable. The project's real-load check requires ≥50% average utilization on each GPU in S1, S2 and S4 and permits one idle GPU in S3. Its averaging interval ends when work drains or the nominal window ends, whichever comes first. The S2 batch finished in about 283 s in both new observations while the goodput denominator stayed 600 s. Final evaluation uses same-session baselines, unseen prompts, lengths and seeds, three runs with the median counting, and 1,000 hidden Quality tasks. [Scorer](../../organizers/score.py) · [Contest config](../../organizers/contest.json) · [Organizer protocol](../../organizers/README.md) · [GPU measurement convention](../pre_gpu_audit.md)

H2.1 scored **+18.6906725** on the full organizer run against the published baseline. Quality was **218/300 (72.67%)**, split 91/100 GSM8K, 74/100 CRUXEval and 53/100 TriviaQA. The published floor is 217/300 (72.33%), leaving one answer of margin. A previously measured same-session FP16 reference reached 227/300, making 218/300 the floor for that comparison. These archives contain no fresh same-session FP16 reference. Preserve the separate FP16 path and run the frozen public Quality check for every finalist. A repeated 218/300 aggregate on the same public set shows reproducibility on that set. Compare alternate permitted representations and numerical paths on aggregate Quality and performance without per-example tuning. [Historical FP16 and AWQ controls](H1_repeat_results.md)

### Sensitivity at H2.1

Above the ratio floor and with positive score, a fractional goodput change $x$ in one scenario changes score by $(\mathrm{Score}+100)[(1+x)^{w_i}-1]$ with all other terms fixed. A one-percentage-point absolute error increase from zero costs 1.187 score points before lost goodput. Quality failure returns zero.

| Scenario | Points for one extra good request | Points for +10% goodput | Extra good requests to reach +20 alone | Counterfactual score |
|---|---:|---:|---:|---:|
| S1 | .160 | 4.026 | 9 | +20.118 |
| S2 | 1.125 | 2.862 | 2 | +20.910 |
| S3 | 1.164 | 2.284 | 2 | +20.975 |
| S4 | .167 | 2.284 | 9 | +20.158 |

S1 has the largest proportional score weight. S2 had 38 E2E misses in H2.1 full. S3 had one late completion, so gaining two good requests requires fitting additional serial work into the 300 s window. These counterfactuals prioritize experiments. They do not predict a full-run score.

## SLA failures and request latency

All six observations had zero errors, timeouts and 429 retries. Listed indexes are one-based in the archived `run.json` scenario array. All unlisted requests passed. S1 and S4 arrays follow completion order. S2 follows submission order.

| Attempt | Good / total | Good/min | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | E2E p50 / p95 (s) | Exact failed record indexes and reasons |
|---|---:|---:|---:|---:|---:|---|
| H2.1 full S3 | 20/21 | 4.00 | .3156 / .4266 | 28.67 / 28.97 | 14.9596 / 15.2284 | Outside window 21 |
| H2.1 full S1 | 259/291 | 64.75 | .6589 / 2.9161 | 107.40 / 120.49 | 27.1962 / 42.3232 | Outside window 260–291 |
| H2.1 full S2 | 26/64 | 2.60 | 141.5202 / 257.5697 | 1,489.98 / 1,953.79 | 233.4570 / 282.1791 | E2E above 207 s at 26–35, 37–64 |
| H2.1 full S4 | 142/156 | 71.00 | .4740 / 1.2580 | 118.35 / 139.59 | 29.6856 / 55.3022 | TTFT 4.2584 s at 98. Outside window 144–156 |
| H3.3 screen S2 | 23/64 | 2.30 | 139.9762 / 256.1479 | 1,692.21 / 2,290.66 | 244.2627 / 281.8278 | E2E above 207 s at 16–17, 26–64 |
| H3.1 screen S4 | 142/154 | 71.00 | .4721 / 1.1204 | 117.78 / 149.39 | 29.9127 / 57.1796 | Outside window 143–154 |

H3.3 lost S2 indexes 16, 17 and 36 relative to H2.1 full and gained no passes. Their E2E changed from 198.919 to 213.302 s, 193.242 to 211.176 s and 201.522 to 207.773 s. TTFT improved slightly for all three. TPOT increased by 197.7, 248.8 and 224.9 ms, respectively. Relative to isolated H2.1 S2, H3.3 lost indexes 16, 17, 31, 36, 38 and 41 and gained no passes. The same seed, identical output lengths, and matching replica token totals support index-level comparison. Individual prompt tokens and scheduler traces are unavailable.

## Engine service-time and token distributions

I pooled Prometheus sums, counts and bucket deltas across both replicas from the last scrape before each scenario to the first scrape after drain. Counts match the loadgen cohort. Ranges cover the buckets containing the p50 and p95 ranks. Engine phase distributions include successful late completions and use different boundaries from client E2E. Output lengths are exact from request usage.

| Attempt | Queue mean and p50 / p95 bounds (s) | Prefill mean and p50 / p95 bounds (s) | Decode mean and p50 / p95 bounds (s) | Prompt mean and p50 / p95 bounds (tokens) | Output min / p50 / p95 / max (tokens) |
|---|---|---|---|---|---|
| H2.1 full S3 | <.001, 0–.3 / 0–.3 | .304, 0–.3 / .3–.5 | 14.567, 10–15 / 10–15 | 336.6, 200–500 / 200–500 | 512 / 512 / 512 / 512 |
| H2.1 full S1 | .005, 0–.3 / 0–.3 | .746, .5–.8 / 2–2.5 | 26.288, 20–30 / 40–50 | 814.9, 500–1,000 / 1,000–2,000 | 100 / 262 / 381 / 400 |
| H2.1 full S2 | 120.805, 120–240 / 240–480 | 13.180, 10–15 / 15–20 | 73.804, 60–120 / 120–240 | 3,535.0, 2,000–5,000 / 2,000–5,000 | 30 / 54 / 76 / 79 |
| H2.1 full S4 | .046, 0–.3 / 0–.3 | .451, .3–.5 / .8–1 | 30.343, 20–30 / 50–60 | 502.7, 200–500 / 500–1,000 | 111 / 284 / 492 / 508 |
| H3.3 screen S2 | 120.925, 120–240 / 240–480 | 14.045, 15–20 / 15–20 | 82.668, 60–120 / 120–240 | 3,535.0, 2,000–5,000 / 2,000–5,000 | 30 / 54 / 76 / 79 |
| H3.1 screen S4 | <.001, 0–.3 / 0–.3 | .456, .3–.5 / .8–1 | 30.744, 20–30 / 50–60 | 502.8, 200–500 / 500–1,000 | 111 / 284 / 492 / 508 |

Moving from H2.1 full to H3.3, S2 mean queue changes from 113.44/127.73 s to 113.31/128.08 s on replicas 0/1. Prefill changes from 13.32/13.05 to 14.26/13.84 s. Decode changes from 74.16/73.47 to 82.21/83.10 s. Isolated H2.1 averaged 121.941 s queue, 13.131 s prefill, and 74.368 s decode at the same 2,048-token limit.

## Replica work, residency, and runtime

All paired values are replica 0 / replica 1. Prompt and output totals include drain. Prefix hit and miss counts are query tokens. Compute and generation rates use counter deltas across the first and last in-window engine scrapes. Five-second gauge peaks and one-second GPU memory peaks are sampled.

| Attempt | Requests | Prompt tokens | Generated tokens | Prefix hits | Prefix misses | Computed prompt tok/s | Generated tok/s |
|---|---|---|---|---|---|---|---|
| H2.1 full S3 | 21 / 0 | 7,069 / 0 | 10,752 / 0 | 0 / 0 | 7,069 / 0 | 23.23 / 0 | 34.35 / 0 |
| H2.1 full S1 | 140 / 151 | 116,413 / 120,727 | 36,239 / 37,862 | 79,360 / 83,328 | 37,053 / 37,399 | 154.40 / 155.75 | 144.75 / 151.60 |
| H2.1 full S2 | 31 / 33 | 110,708 / 115,531 | 1,743 / 1,764 | 3,712 / 0 | 106,996 / 115,531 | 382.12 / 412.60 | 6.22 / 5.93 |
| H2.1 full S4 | 78 / 78 | 37,525 / 40,891 | 23,736 / 21,297 | 17,920 / 21,120 | 19,605 / 19,771 | 165.92 / 166.29 | 198.09 / 178.31 |
| H3.3 screen S2 | 31 / 33 | 110,708 / 115,531 | 1,743 / 1,764 | 3,712 / 0 | 106,996 / 115,531 | 389.07 / 420.10 | 6.34 / 5.58 |
| H3.1 screen S4 | 78 / 76 | 37,295 / 40,139 | 23,185 / 21,451 | 17,280 / 20,352 | 20,015 / 19,787 | 167.38 / 165.45 | 197.54 / 180.11 |

| Attempt | Running peak | Waiting peak | Peak KV % | Preemptions | Avg GPU % | Peak VRAM MiB | Free at peak MiB |
|---|---|---|---|---|---|---|---|
| H2.1 full S3 | 1 / 0 | 0 / 0 | 2.18 / 0 | 0 / 0 | 99.94 / 0 | 12,579 / 12,569 | 2,781 / 2,791 |
| H2.1 full S1 | 17 / 17 | 3 / 0 | 29.11 / 32.02 | 0 / 0 | 100 / 100 | 12,675 / 12,661 | 2,685 / 2,699 |
| H2.1 full S2 | 13 / 12 | 29 / 31 | 100 / 100 | 2 / 1 | 93.29 / 99.65 | 12,675 / 12,757 | 2,685 / 2,603 |
| H2.1 full S4 | 32 / 31 | 1 / 0 | 35.81 / 33.33 | 0 / 0 | 98.65 / 97.50 | 12,675 / 12,757 | 2,685 / 2,603 |
| H3.3 screen S2 | 14 / 14 | 29 / 31 | 99.75 / 97.35 | 0 / 0 | 92.58 / 99.29 | 13,581 / 13,585 | 1,779 / 1,775 |
| H3.1 screen S4 | 32 / 33 | 0 / 0 | 35.05 / 36.52 | 0 / 0 | 98.33 / 98.32 | 12,481 / 12,495 | 2,879 / 2,865 |

Router attempts matched these counts and no admissions were rejected. Both S2 runs had 57 sticky hits, six sticky fallbacks and one idle dispatch. H2.1 S1 had 274 sticky hits and 16 fallbacks, H2.1 full S4 had 139 and 16, and H3.1 S4 had 135 and 18. Each also had one idle dispatch. Router upload-plus-selection p95 was 179–503 μs across the new observations. Pure selection CPU time is unavailable. Hits accounted for 68.17/69.02% of S1 queried tokens, 3.35/0% on S2 and 47.75/51.65% on full S4.

All launch logs report vLLM 0.34.0, dual TP1, AWQ checkpoint revision 4da05a8edb55c6046cce958586c33b61da07bb79, FP16 activations, automatic FP16 KV, TRITON_ATTN and MarlinLinearKernel. Torch 2.14.0, Transformers 5.22.2 and Triton 3.8.0 match. Both engines use prefix caching and chunked prefill with a 2,048-token budget. H2.1 allocates 688 64-token blocks or 44,032 tokens per engine. H3.3 allocates 792 or 50,688 tokens (+15.1%). H3.1 allocates 680 or 43,520 tokens. The scheduler frees KV blocks and requeues requests on preemption, which requires recomputation. The archive counts three such events in H2.1 S2 and zero in H3.3. Exact recomputed tokens are unavailable. [Pinned scheduler](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py)

All three run FULL_AND_PIECEWISE CUDA graphs and Inductor. H2.1 and H3.3 capture decode sizes 1, 2, 4, 8, 16, 24, 32 in 4 s and 0.11 GiB per replica. H3.1 extends capture through 40 and 48 and uses 5 s and 0.15 GiB per replica. Replay hit rates and per-kernel timings are unavailable. The H2.1 cold launch reached health in 445 s. Warm H3.3 and H3.1 took 76 and 115 s. Those launch times include setup. All three recorded wrapt 2.5.2 and a clean post-install pip check.

## Bottlenecks and follow-up

- **More KV capacity increased S2 residency without reducing queues.** Mean running went from 9.25/9.75 to 10.23/11.05 while peak waiting stayed 29/31. It removed three preemptions, yet mean decode rose 8.86 s, prefill .87 s and client TPOT p95 337 ms. E2E median increased 10.81 s. H3.3 also regressed against the isolated H2.1 S2 control. Defer .95 until a controlled scheduler test shows a reason to revisit memory.
- **Decode contention is the leading S2 explanation to test.** A larger active set of long-context requests can increase KV traffic and time per decode step while arrivals remain queued. Higher measured residency and slower decode support that interpretation. Batch composition, kernel launch stalls and hardware bandwidth were unmeasured. vLLM's estimated byte counters were zero with MFU telemetry disabled, and GPU activity alone cannot distinguish bandwidth from compute or launch overhead. Test a bounded scheduler change and compare residency, phase times, cutoff crossings and utilization.
- **Aggregate routing imbalance did not worsen.** S2 prompt, generated and cached totals per replica match exactly across the two runs. Replica 1 still handled 4.4% more prompt tokens with ~15 s more mean queue. Time-local imbalance remains possible. Isolate token-load experiments and guard S1/S4 prefix reuse.
- **The 48-sequence limit did not bind in observed S4 samples.** H3.1 INFO snapshots peaked at 32/31 running, while five-second Prometheus reached 32/33. Both sources recorded zero waiting. H3.1 matched the full run's 71.0 good/min and fell 0.5/min short of isolated H2.1. Focus on steady-state decode and deadline drain before revisiting a 64 cap.
- **S3 and S1 have decode opportunities.** Every in-window request met its SLO. Engine decode averaged 14.6 s for the 512-token S3 outputs and 26.3 s over S1 requests. Faster decode can fit more useful completions in the windows. Measure speculation acceptance, generation behavior and cross-scenario regressions before promotion.

[Experiment comparison](experiment_comparison.csv) · [Complete H2 controls](H2_complete_analysis.md)
