# Experiment history

Goodput is good requests per minute. All numbers below are verified measurements from the named runs unless labeled as a hypothesis or a counterfactual. Full scores require one stack, Quality and all four scenarios. Hardware pairs and runtime cache histories can differ between runs. [Exact per-attempt table](experiments/experiment_comparison.csv) · [All indexed archive names and checksums](ARCHIVE_MANIFEST.csv)

## H1 — FP16 control and replicated INT4

`first_gpu_session.zip` contains the completed run `20261202T055229Z-b8b4b628` and an earlier startup-only attempt. It is the repeated H1 session. The separate earlier completed H1 archive is unavailable.

| Variant | Exact change or role | Good/min in S1 / S2 / S3 / S4 | Public Quality | Decision |
|---|---|---:|---:|---|
| FP16 TP2 | Unchanged organizer launcher, half precision, split over both GPUs | 55.25 / 3.60 / 3.20 / 56.00 | 227/300 | Keep as the Quality control and fallback. +11.1 against published baseline. |
| Single INT4 | Pinned AWQ, one TP1 engine, isolated S3 | — / — / 4.00 / — | 218/300 | Confirmed single-card feasibility and faster S3 than FP16 in this session. |
| Dual INT4 | Same AWQ with two independent TP1 engines, request router, 16 sequences and 2,048 batched tokens per card | 65.75 / 2.70 / 4.00 / 26.00 | 218/300 | +0.0 against same-session FP16. One S1 timeout and zero scoring errors. Preserve architecture for tuning. |

The original venv command failed on missing ensurepip. The notebook now checks the environment's own Python and pip, cleans up bad environments and uses a virtualenv fallback seeded by system pip. [H1 repeat](experiments/H1_repeat_results.md) · [H1 raw-log details](experiments/H1_raw_logs_analysis.md)

## H2 — Sequence and batch control

All cases used dual AWQ TP1 at a 0.90 memory target and 8,192 context, request-count-based routing, prefix caching, chunked prefill, and no speculation.

| Profile | Sequences / batched tokens per replica | Verified S2 / S4 screens | Decision |
|---|---:|---:|---|
| H2.0 | 16 / 2,048 | — / 26.00 | S4 reproduction. Queue bottleneck at the 16-sequence cap. |
| H2.1 | 32 / 2,048 | 2.90 / 71.50 | Promote as non-speculative INT4 control. S4 TTFT p95 25.3034 → 1.3073 s versus H2.0. |
| H2.2 | 32 / 4,096 | 2.60 / 73.00 | Small S4 gain and lower S2. Preserve for controlled comparisons. |
| H2.3 | 32 / 8,192 | 2.90 / 71.50 | No material goodput gain over H2.1. |
| H2.4 / H2.5 | 16 / 4,096 and 16 / 8,192 | Unmeasured | Deferred. |

The seven H2 screens had zero errors/timeouts. In S2, only 12–13 requests ran per replica at peaks while KV approached 100%. Mean queue time was 117–122 s. All S2 misses exceeded the 207 s E2E gate. In S4, moving to 32 largely eliminated TTFT misses and shifted losses to late completions. The H2.1 isolated S2 archive `H2.1-20261202T122008Z-1e801c3e.zip` has a computed local SHA and no sidecar. [H2 complete analysis](experiments/H2_complete_analysis.md)

## H3 — Memory, higher concurrency and full reference

- **H2.1 full**, `H2.1-20261202T161043Z-450592a5.zip`, scored **+18.69067252** against the published baseline with **218/300**, goodput **64.75 / 2.60 / 4.00 / 71.00** and no errors/timeouts. Local GPU utilization passed.
- **H3.3**, 32/2,048 with memory target 0.93, produced S2 **2.30/min**. KV rose from 44,032 to 50,688 tokens per card and preemptions fell from three to zero. Mean queue stayed near 121 s and decode rose from 73.80 to 82.67 s versus H2.1 full. Higher residency and decode contention are plausible explanations. Actual bandwidth was unmeasured.
- **H3.1**, 48/2,048 at 0.90, produced S4 **71.00/min**. Log and Prometheus peak counts differed slightly but both stayed below 48 and showed zero waiting. Defer **H3.2** (64 sequences at 0.90) and **H3.4** (32 sequences at 0.95). H3.1's ZIP has no sidecar. [H3 diagnostic report and three archive names](experiments/H3_diagnostic_report.md)

## H4 — Routing, scheduler cap, n-gram

Unless stated, H4 uses H2.1 engine settings and 0.90 memory target.

| Profile | Isolated change | Verified result | Decision |
|---|---|---|---|
| H4.0 | H2.1-equivalent requests control | S2 2.60, S3 4.00 | Reuse as no-spec control. |
| H4.1 | Token workload routing | S2 2.70 with one extra good request and more actual KV | Insufficient to attribute gains to routing. |
| H4.2–H4.5 | Hybrid, KV pressure, prefix affinity, and 1,024-token long-prefill threshold respectively | Unmeasured | Defer until a Quality-cleared configuration and matched evidence. |
| H4.6 | Active cap 10 with a 32-sequence engine envelope | S2 3.00, S1 5.00 with 12 timeouts, S4 15.50 with nine timeouts | Reject as a stack-wide setting. Bound admission adaptively only as a separate experiment. |
| H4.7 screens | Request-local n-gram K2, lookup 2–4, standard target verification | S1 69.75, S2 2.60, S3 4.80, S4 71.50 | Advance to full. The isolated S1 had two timeouts. |
| H4.7 full | Same fixed stack for public Quality and all scenarios | **+28.17552201**, **217/300**, S1–S4 **71.00 / 2.60 / 5.00 / 71.00** | Preserve archive and exact profile as the historical performance control. Quality was on the cutoff. |

H4.7 full archive `H4.7-20261203T061815Z-1485867e.zip` had zero errors/timeouts/retries and passed GPU utilization. Acceptance was **18.62%, 6.67%, 16.20%, 18.49%** in S1–S4. S3 accepted 14.04% at position two. Neither these metrics nor S3 service time isolate verification overhead. [Eleven H4 archives and diagnostics](experiments/H4_diagnostic_report.md) · [Reproducibility manifest](experiments/H4.7_reference.json)

## H5 — Speculative width, adaptive admission and Quality repeat

| Profile | Isolated change relative to H4.7 unless noted | Verified result or disposition |
|---|---|---|
| H4.7 controls | Same settings | S3 **4.80**, S2 **2.80**, later public Quality **216/300**. |
| H5.1 | N-gram K3, lookup 2–4 | S3 **4.80** matched control. Acceptance 12.49% vs 16.20%. Stop the depth sweep on current evidence. |
| H5.2 / .3 / .4 | K4, K5, and K2 with lookup 3–4 respectively | Unmeasured, deferred. Dynamic n-gram can vary verification width in source, but the pinned V2 proposer still launches full static-width drafting work. |
| H5.5 | Token routing with legacy estimator | S2 **2.80**, matching control. Exact output reservation was incorrect for many requests. |
| H5.6 | 4,096 batched tokens with n-gram K2 | S1 **70.25** on a different pair/KV profile. Causal improvement unproven. |
| H5.7 | Adaptive admission with requests routing and legacy estimator | S2 **2.90**, S1 **71.25**, S4 **74.50**. Quality-only **216/300**. Keep as a performance candidate. |
| H5.8 | Adaptive admission without speculation, against H4.0 | Unmeasured, attribution probe only. |

All eight H5 screens had zero errors or timeouts. H5.5 and H5.7 each estimated zero output for 55/64 S2 requests after an inflated prompt estimate hit 8,192. Actual prompt lengths were within 5,000 and all budgets were met. H5.7 S2 spilled 54/64 past the soft gate. Adaptive decisions did not intervene during its Quality run. The two latest Quality archives are `H4.7-20261203T093521Z-b5a43e36.zip` and `H5.7-20261203T094057Z-a8090385.zip`. They ran on the same pair as each other, while the historical H4.7 archive ran on another pair and commit. Differences in archived answer tails establish instability, without isolating quantization, graph execution, speculative verification or batch effects. [Ten H5 archives, exact SLA misses, and Quality analysis](experiments/H5_diagnostic_report.md)

## H6 — Quality-only precision and execution controls

| Profile | Public Quality | Disposition |
|---|---:|---|
| H4.7 / H6.1 | 218/300 each | Same-pair K2 and no-spec AWQ tied in aggregate. Retain as controls. |
| H6.5 | 227/300 | Stock FP16 TP2 reproduced the historical Quality anchor. |
| H6.6 | 212/300 | Pinned GPTQ W4A16 ran on Marlin on both T4s and missed Quality. |
| H6.3 | 216/300 | Graphs disabled and compilation retained. The completed run used the fixed parser and fell below the public gate. |
| H6.2 | 218/300 | Eager on the same second pair and commit as H6.3. Below the project screening threshold. |

The six archives are indexed with their sidecars, commits and actual KV capacities. H6.4 prefix-cache off, H6.7/H6.8 V2 estimator, H6.9 AWQ TP2 and H6.10 eager K2 remain unmeasured. [H6 diagnostic report](experiments/H6_diagnostic_report.md) · [H6 plan](experiments/H6_optimization_plan.md)

## H7 — FP16 TP2 Quality recovery

H7.1 dual W8A8 reached 218/300 and H7.2 mixed INT8 MLP with FP16 attention reached 220/300 in Quality-only runs. H7.3 stock FP16 TP2 plus n-gram K2 gave **228/300** in both a Quality-only run and the subsequent full run. It scored **+19.85127** against the published baseline, with S1–S4 goodput of **64.75 / 3.20 / 4.00 / 57.50** good/min and zero request errors. The archive contains two-card utilization and engine-level KV, preemption and speculation evidence. [H7 diagnostic report](experiments/H7_diagnostic_report.md) · [H7 matrix](experiments/H7_optimization_plan.md)

## H8 — FP16 TP2 screens

H8 preserves H7.3 and varies one setting per arm. It screens 4,096 and 8,192 batched tokens on S2/S1/S4, draft widths one and three on S3, and two attention and communication options with actual dispatch checks. GPU results are pending. [H8 run order](experiments/H8_optimization_plan.md) · [Kaggle notebook](../notebooks/eighth_gpu_optimization.ipynb)

## December 5 FP16 follow-up

- H7.3 full attempt H7.3-20261205T093608Z-c685c2ea scored +19.7 against the published baseline, with Quality 227/300 and goodput 64.50 / 3.20 / 4.00 / 57.50. In S2 the 33rd and 39th fastest completions took 208.21 s and 231.40 s against the 207 s cutoff.
- H8.5a-20261205T115912Z-7fd952b4 ran FlexAttention and achieved 14 good S2 requests out of 64 (1.40/min). H8.5b-20261205T125124Z-1c9807dc initialized FlashInfer PCIe IPC on two SM75 GPUs and achieved 19 good S3 requests (3.80/min). Both screens ran on the same pair at afd75a3. The December 5 H7.3 full used a different pair. Neither kernel screen provides a new full score.
- H8.6 tests a 1,024-token budget with the H7.3 weights, TP and speculation settings. Its performance and Quality await measurement.
