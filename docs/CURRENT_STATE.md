# Current state

**Evidence snapshot, 2026-12-04.** Last tested implementation commit is `835aae9954e1f55747a4c3a1e5e2055851541665`. The handoff documentation is on top of that code in [GitHub main](https://github.com/Dark-Ak06/qwen3-8b-2xt4-inference/tree/main). Start from the latest checkout of `main`.

**Ready for Quality-only H6 screening. Submission readiness remains open.** H5 is the latest measured GPU stage. H6 has CPU checks and pinned-source review, with no GPU measurements yet. The latest two GPU artifacts are H4.7 and H5.7 Quality-only on December 3 at 09:35 and 09:40 UTC. Both gave 216/300, below the public gate of 217/300.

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
- **Next Quality profiles:** H6.1 is the no-spec AWQ control. H6.5 is stock FP16 TP2. H6.6 is the pinned GPTQ candidate. Numerical execution and routing probes remain isolated under the other H6 profiles. [Quality-first notebook](../notebooks/sixth_gpu_optimization.ipynb)

## Open work

| Area | Current evidence and blocker |
|---|---|
| Quality reproducibility | H4.7 changed 33 stored answer tails on repeat, across a different GPU pair and code commit, with identical model and package versions. No transport errors and no adaptive intervention in the H5.7 Quality run. Pin a same-pair no-spec AWQ comparison and a fresh FP16 control. Target repeated 222–225/300 or above. |
| S2 long-context regime | Archive peaks approach full KV with only 12–14 running per replica and roughly 113–122 s mean queue time. Baseline 3.3/min still exceeds the best consistent INT4 control. Larger memory increased decode time in H3.3. Bandwidth and scheduling causality remain unmeasured. |
| Token estimator and admission | Legacy estimated zero output for 55/64 S2 requests in H5.5 and H5.7. H6's opt-in V2 fixes budget separation in CPU tests and remains approximate. Actual GPU scheduling, spill, fairness and performance effects need H6.7/H6.8 measurements after Quality. |
| Alternatives and launch | H6.6 metadata, provenance and pinned SM75 kernel eligibility were checked. Actual GPTQ and AWQ TP2 startup, JIT, headroom and Quality remain unmeasured. EAGLE3 draft provenance and runtime fit are open. Cold anonymous launch timing of a final stack remains to be verified. |

At the implementation checkpoint, **50 Linux CPU tests** passed. Shell syntax and notebook compilation passed, and all nine organizer SHA-256 values matched original Git blobs. The handoff adds documentation only. [Next execution order](ROADMAP.md) · [Exact scorer and gates](PROJECT_CONTEXT.md#exact-scoring-and-gates)
