# Roadmap

H7.3 restored public Quality to 228/300 and scored +19.85127 in the full run against the published baseline. Use the December 5 deadline to prioritize measured FP16 TP2 performance gains while confirming the Quality margin of the finalist. [Status and blockers](CURRENT_STATE.md) · [Completed attempts](EXPERIMENT_HISTORY.md)

## December 5 deadline run

Start with **H8.6 on S2**. It keeps H7.3 FP16 TP2 and two speculative tokens and sets the batch budget to 1,024. Larger budgets already lost to the matched 2,048-token control. Smaller prefill chunks may let active decodes finish sooner, but can delay the first token. Compare total E2E latency and good requests on the same pair. The notebook defaults to this screen.

The December 5 full H7.3 scored +19.7 with 227/300 and 32 good S2 requests. At its other measured goodputs and zero errors, 33 good S2 requests would give +20.61, 38 would give +24.94 and 39 would give +25.76. Advance a promising screen to Quality-only, then full at 222/300 or better. For a small improvement, check S1 before committing the time for full validation.

## Original H8 screening order

Import [eighth_gpu_optimization.ipynb](../notebooks/eighth_gpu_optimization.ipynb) on **GPU T4 ×2** with Internet enabled. Keep the same physical pair for matched screens for paired comparisons. The initial H8 matrix was run in the order below.

1. S2 runs **H8.1 → H7.3 → H8.2**.
2. S1 runs **H7.3 → H8.1 → H8.2**.
3. S4 runs **H7.3 → H8.1 → H8.2**.
4. S3 runs **H7.3 → H8.3 → H8.4**.
5. Test **H8.5a on S2** for FlexAttention, then **H8.5b on S3** for FlashInfer PCIe IPC.

Advance viable winners to Quality-only and then a full run at **222/300** or higher on the same profile and commit. Confirm effective launch settings, live kernels, at least 768 MiB sampled free VRAM per card, all required request lengths, and both-GPU utilization before promotion.

Save ZIPs, SHA-256 sidecars and the merged CSV under `/kaggle/working/h8_diagnostics`. Carry historical results through `RECOVERY_SOURCES`. See the [H8 plan](experiments/H8_optimization_plan.md) for execution and promotion criteria and the [H7 report](experiments/H7_diagnostic_report.md) for the measured control.

## Later optional experiments

| Rank | Hypothesis | Compare and stop condition | Risk and cost |
|---:|---|---|---|
| 1 | Correct token pressure can improve S2 admission and load distribution | Test H6.7 vs H5.7 and H6.8 vs H5.5 for attribution when their Quality gates pass. If the frozen n-gram arms fail Quality, create one equivalent opt-in change on the new cleared stack. Inspect actual KV, spill, queue, decode, and good completions. Require reproducible improvement with intact S1/S4 and no new request failures. | Low engine compatibility risk, medium scheduling risk. One matched S2 screen per arm plus loaded checks. |
| 2 | A different precision/topology can trade larger context capacity for better Quality or throughput | Revisit H7 precision paths only with a way to improve their measured Quality. Use H6.9 to test AWQ TP2 only if a larger shared cache or numerical decomposition is worth evaluating. Compare on the same pair and measure PCIe communication. | Medium kernel, throughput and memory risk. Quality first, then paired S2 and loaded screens. |
| 3 | Long-context scheduling or a leaner kernel can reduce S2 decode/queue pressure | Profile ordinary mixed requests first. Choose one of prefill interval/chunk scheduling, same-weight Turing linear backend, or graph sizing only if traces show a plausible bottleneck. Stop when E2E and qualifying completions do not improve. | Medium risk. Profiling plus one matched screen and a Quality repeat. |
| 4 | Compressed KV or alternate FP16 attention can improve service time or effective capacity | Probe pinned SM75-eligible per-head INT8 KV or FLEX_ATTENTION separately, after confirming load, real kernel dispatch, long-context semantics and Quality. Capacity alone already regressed S2 once. | High numerical/performance uncertainty. Startup and Quality, then S2 and S1/S4. |
| 5 | A compatible draft can improve S3 and loaded goodput | Keep K2 as the measured reference. Defer deeper n-gram after K3 tied K2. EAGLE3, small drafts and dynamic speculation need proof of anonymous availability, independent provenance, FP16 math, SM75 runtime and memory fit. Compare loaded verification overhead before promotion. | High compatibility and Quality risk. Runtime proof, S3, loaded scenarios and repeated Quality. |

At H7.3, one extra S2 good completion is worth about **0.93 score points** with other terms fixed. S1 has the largest proportional weight. S3 has diminishing returns and S2 has a hard offered-count cap. Use these tradeoffs to choose hypotheses, then remeasure the whole stack. Avoid repeating the earlier AWQ scheduling sweeps without evidence identifying a relevant limit. [H8 score sensitivity](experiments/H8_optimization_plan.md#control-and-priorities) · [Pinned kernel and draft investigation](experiments/H6_quality_and_runtime.md)

Freeze the best stable build after each meaningful advance. Continue past +30 and +50 while measured opportunities remain. Qualify the complete combined profile on Quality, all scenarios and a cold anonymous launch. Keep the previous passing reference and FP16 fallback. Stop individual branches on reproducible regressions, failure of a gate, or exhausted justified GPU budget.
