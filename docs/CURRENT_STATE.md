# Current state

**Deadline update, 2026-12-05.** H7.3 full repeated at +19.7 with Quality 227/300. H8.5a FlexAttention produced 1.40/min on S2. H8.5b successfully initialized FlashInfer PCIe IPC and produced 3.80/min on S3. H8.6 is an unmeasured 1,024-token batch-budget probe on the FP16 control. [Deadline run](ROADMAP.md#december-5-deadline-run)

**Earlier evidence, 2026-12-05.** H7.3 remains the FP16 TP2 control. Four H8-phase screens are indexed. In matched S2, H7.3 achieved 3.50 good/min versus 3.20 for H8.1 and 3.30 for H8.2. The two reported startup timeouts have no available diagnostic ZIPs. Use the latest checkout for the startup fixes and phase logs. [H8 startup and screening evidence](experiments/H8_startup_diagnostics.md)

**H7.3 recovered Quality and needs a performance margin.** It scored **+19.85127** against the published baseline with **228/300 Quality** in the full run. S1–S4 goodput was **64.75 / 3.20 / 4.00 / 57.50** good/min. H7.1 and H7.2 scored 218/300 and 220/300 in Quality-only runs. [Verified H7 results](experiments/H7_diagnostic_report.md)

## Best score and best per-scenario results

The historical full score is **+28.17552201 (+28.2 printed)** on H4.7 against the published baseline. It used Quality **217/300**, zero request errors/timeouts/retries, and passed both-GPU utilization in S1/S2/S4. H2.1 full scored **+18.69067252** with Quality **218/300**. The repeated H4.7 Quality drop makes the archived pass insufficient evidence of reproducible qualification. The organizer's hidden, same-session three-run median remains unknown.

| Scenario | Best observed good/min | Evidence | H4.7 full |
|---|---:|---|---:|
| S1 | 71.25 | H5.7 isolated screen | 71.00 |
| S2 | 3.60 | H1 FP16 TP2 full. Best INT4 screen is H4.6 at 3.00, with severe regressions elsewhere. | 2.60 |
| S3 | 5.00 | H4.7 full | 5.00 |
| S4 | 74.50 | H5.7 isolated screen | 71.00 |

The best rows come from separate workloads and configurations. They do not define a combined contest score. [H4 reference](experiments/H4.7_reference.json) · [H5 diagnostics](experiments/H5_diagnostic_report.md) · [History and archive index](EXPERIMENT_HISTORY.md)

## Active configurations

- **Production default:** AWQ dual TP1 at 16 sequences, 2,048 batched tokens, 8,192 context, 0.90 memory target, request routing with legacy estimator and adaptive off, speculation off. It is a stable launch default. [Default flags](../configs/default.env)
- **Frozen controls:** H4.7 is 32/2,048/0.90 with K2 lookup 2–4 and default request routing. H5.7 adds adaptive admission, with the legacy estimator. H2.1 has the same engine limits without speculation. Stock FP16 TP2 is the Quality anchor with a historical 227/300. [Profile directory](../configs/experiments/) · [FP16 baseline](../organizers/serve_baseline.sh)
- **Next profiles:** H8.1–H8.4 vary the FP16 TP2 batching budget or n-gram draft width. H8.5a and H8.5b probe attention and TP communication independently. H7.3 remains the matched control for all H8 screens. [H8 notebook](../notebooks/eighth_gpu_optimization.ipynb)

## Open work

| Area | Current evidence and blocker |
|---|---|
| Quality reproducibility | H7.3 scored 228/300 in both the Quality-only and full runs. Validate the exact H8 finalist with Quality-only and a full run, each at 222/300 or better. |
| FP16 TP2 throughput | H7.3 had zero preemptions and a median S2 E2E latency of 209.27 s against a 207 s cutoff. Test the 4,096 and 8,192 batched-token limits on S2, S1 and S4, then test draft widths one and three on S3. |
| Kernel eligibility | H7.3 selected Triton attention and advertised FlexAttention. The TP communication list had custom all-reduce first and PyNCCL fallback. Verify actual H8 selection, speed, headroom and cold launch. |

[Next execution order](ROADMAP.md) · [Exact scorer and gates](PROJECT_CONTEXT.md#exact-scoring-and-gates)
