# Roadmap

Restore a reliable Quality margin before using GPU time on performance. Continue optimizing the official reproducible score while the measured benefit justifies the cost. [Status and blockers](CURRENT_STATE.md) · [Completed attempts](EXPERIMENT_HISTORY.md)

## Next Kaggle session

Import [seventh_gpu_optimization.ipynb](../notebooks/seventh_gpu_optimization.ipynb) on **GPU T4 ×2** with Internet enabled. Use Quality-only mode and keep the same physical pair for matched measurements.

1. **H7.1** dual W8A8 for all decoder projections.
2. **H7.2** dual W8A8 MLP with FP16 attention if H7.1 misses Quality and its shared runtime path and memory leave H7.2 eligible.
3. **H7.3** stock FP16 TP2 settings plus n-gram K2 if the INT8 paths fail to clear.
4. **Alternative INT4** remains deferred until a distinct checkpoint has verified provenance and SM75 eligibility.

Repeat a candidate once from a fresh engine after it reaches **222/300**. The same profile and commit need two completed attempts at or above that mark before screening. Start with S2 for INT8 or S3 for n-gram. Use H6.5 when a matched unchanged FP16 baseline is needed. Confirm live kernels, at least 768 MiB sampled free VRAM per card, all required request lengths, and both-GPU utilization before promotion.

Save ZIPs, SHA-256 sidecars and the merged CSV under /kaggle/working/h7_diagnostics. Carry historical results through RECOVERY_SOURCES. See the [H7 matrix](experiments/H7_optimization_plan.md) for stop rules, memory and provenance, and the [H6 report](experiments/H6_diagnostic_report.md) for completed runs.

## After a stable Quality result

| Rank | Hypothesis | Compare and stop condition | Risk and cost |
|---:|---|---|---|
| 1 | Correct token pressure can improve S2 admission and load distribution | Test H6.7 vs H5.7 and H6.8 vs H5.5 for attribution when their Quality gates pass. If the frozen n-gram arms fail Quality, create one equivalent opt-in change on the new cleared stack. Inspect actual KV, spill, queue, decode, and good completions. Require reproducible improvement with intact S1/S4 and no new request failures. | Low engine compatibility risk, medium scheduling risk. One matched S2 screen per arm plus loaded checks. |
| 2 | A different precision/topology can trade larger context capacity for better Quality or throughput | Apply the H7 precision matrix first. Use H6.9 to test AWQ TP2 only if a larger shared cache or numerical decomposition is worth evaluating. Compare on the same pair and measure PCIe communication. | Medium kernel, throughput and memory risk. Quality first, then paired S2 and loaded screens. |
| 3 | Long-context scheduling or a leaner kernel can reduce S2 decode/queue pressure | Profile ordinary mixed requests first. Choose one of prefill interval/chunk scheduling, same-weight Turing linear backend, or graph sizing only if traces show a plausible bottleneck. Stop when E2E and qualifying completions do not improve. | Medium risk. Profiling plus one matched screen and a Quality repeat. |
| 4 | Compressed KV or alternate FP16 attention can improve service time or effective capacity | Probe pinned SM75-eligible per-head INT8 KV or FLEX_ATTENTION separately, after confirming load, real kernel dispatch, long-context semantics and Quality. Capacity alone already regressed S2 once. | High numerical/performance uncertainty. Startup and Quality, then S2 and S1/S4. |
| 5 | A compatible draft can improve S3 and loaded goodput | Keep K2 as the measured reference. Defer deeper n-gram after K3 tied K2. EAGLE3, small drafts and dynamic speculation need proof of anonymous availability, independent provenance, FP16 math, SM75 runtime and memory fit. Compare loaded verification overhead before promotion. | High compatibility and Quality risk. Runtime proof, S3, loaded scenarios and repeated Quality. |

At H4.7, one extra S2 good completion is worth about **1.215 score points** with other terms fixed. S1 has the largest proportional weight. S3 has diminishing returns and S2 has a hard offered-count cap. Use these tradeoffs to choose hypotheses, then remeasure the whole stack. Avoid repeating greater batch size, 48/64 sequences, higher KV targets, static cap 10 or deeper n-gram without new evidence identifying a relevant limit. [Official sensitivity and headroom](experiments/H4_diagnostic_report.md#scorer-sensitivity-and-limits) · [Pinned kernel and draft investigation](experiments/H6_quality_and_runtime.md)

Freeze the best stable build after each meaningful advance. Continue past +30 and +50 while measured opportunities remain. Qualify the complete combined profile on Quality, all scenarios and a cold anonymous launch. Keep the previous passing reference and FP16 fallback. Stop individual branches on reproducible regressions, failure of a gate, or exhausted justified GPU budget.
