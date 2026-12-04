# Current state

**Evidence snapshot, 2026-12-04.** The latest GPU results used commit 4e44cb014219694a1e21a44500a1ea778b916baa. H7 is prepared for Quality-only GPU trials. Start from the latest checkout of [GitHub main](https://github.com/Dark-Ak06/qwen3-8b-2xt4-inference/tree/main).

**Quality remains the blocker.** H6.3 and H6.2 measured 216/300 and 218/300 respectively. The earlier H6 pair measured H4.7 and H6.1 at 218/300 each, stock FP16 TP2 at 227/300, and GPTQ at 212/300. All measured optimized H6 profiles fell short of the 222/300 project threshold. [Verified H6 results](experiments/H6_diagnostic_report.md)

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
- **Next Quality profiles:** H7.1 is dual INT8 W8A8. H7.2 preserves FP16 attention while using INT8 MLP projections. H7.3 adds n-gram K2 to FP16 TP2. H6.5 remains available as the unchanged FP16 control. [H7 notebook](../notebooks/seventh_gpu_optimization.ipynb)

## Open work

| Area | Current evidence and blocker |
|---|---|
| Quality reproducibility | Same-pair AWQ K2 and no-spec attempts tied at 218/300. Graphs off and eager on a second pair gave 216/300 and 218/300. Test a different precision path and require two fresh runs at 222/300 or higher. |
| S2 long-context regime | Archive peaks approach full KV with only 12–14 running per replica and roughly 113–122 s mean queue time. Baseline 3.3/min still exceeds the best consistent INT4 control. Larger memory increased decode time in H3.3. Bandwidth and scheduling causality remain unmeasured. |
| Token estimator and admission | Legacy estimated zero output for 55/64 S2 requests in H5.5 and H5.7. H6's opt-in V2 fixes budget separation in CPU tests and remains approximate. Actual GPU scheduling, spill, fairness and performance effects need H6.7/H6.8 measurements after Quality. |
| Alternatives and launch | GPTQ W4A16 confirmed SM75 dispatch and missed Quality. H7 is source-checked with memory estimates. Actual H7 startup, KV capacity, Quality and cold anonymous launch timing remain to be measured. |

[Next execution order](ROADMAP.md) · [Exact scorer and gates](PROJECT_CONTEXT.md#exact-scoring-and-gates)
