# Roadmap

Restore a reliable Quality margin before using GPU time on performance. Continue optimizing the official reproducible score while the measured benefit justifies the cost. [Status and blockers](CURRENT_STATE.md) · [Completed attempts](EXPERIMENT_HISTORY.md)

## Next Kaggle session

Import [sixth_gpu_optimization.ipynb](../notebooks/sixth_gpu_optimization.ipynb), select **GPU T4 ×2**, enable Internet, and run the bootstrap. It clones or fast-forwards the public repository into `/kaggle/working/qwen3-8b-2xt4-inference`. Use the same GPU pair for matched controls. Keep the pinned package constraints, expected weight revision, and logged actual kernels. Run Quality-only with `MODE = "quality"` and `SCENARIO = None`. After each edit, rerun the selection and subsequent cells. No GPU command is needed to prepare the repository.

| Priority | Set `EXPERIMENT` | Purpose and decision | Warm GPU time |
|---:|---|---|---:|
| 1 | `"H4.7"`, then `"H6.1"` | Quality-only matched n-gram K2 vs no-spec AWQ. Compare complete source aggregates. Repeat a result at or above 222/300. If both miss, retain them as controls and advance to the precision comparison. | 3–7 min each |
| 2 | `"H6.5"` | Same-session unchanged FP16 TP2 Quality anchor. Check that the public baseline reproduction is credible before attributing INT4 differences to representation. | 4–8 min, cold FP16 download extra |
| 3 | `"H6.6"` | Pinned GPTQ W4A16 with the same topology as H6.1. Require expected Marlin dispatch and 768 MiB sampled free VRAM per card. Repeat a pass. Stop on reproducible loader/JIT, capacity or Quality failure. | 3–7 min, cold GPTQ download extra |
| 4 | `"H6.3"`, then `"H6.2"` conditionally | Use H6.1 as the control. Isolate graph replay first, then eager if the comparison warrants it. A compiler cache probe uses the same profile and `COLD_COMPILE = True`. | 3–10 min each |
| 5 | `"H6.4"`, `"H6.9"`, or `"H6.10"` only with evidence | Prefix-cache off, AWQ TP2 decomposition, or K2 plus eager. Use one intervention with its proper control. Prefix reuse had zero hits in archived Quality, so this branch has low priority. | 3–10 min each |

Use **two completed Quality-only runs at or above 222/300** on the same commit and profile before H6 allows screening or a full run. Aim for **225/300 or above**, repeated on a second GPU pair before promotion. Use independently permitted data for development checks. Confirm Quality using the original evaluator and avoid tuning on its individual answers.

For a Quality-cleared candidate set `MODE = "screen"`, `SCENARIO = "S2"`, then screen S1 and S4 with the same profile if S2 or another target improves. Use S3 for single-stream or speculative changes. Pair meaningful wins with the matching control on the same host when the historical controls differ in hardware or cache state. Set `MODE = "full"`, `SCENARIO = None` for the strongest candidate. The full mode runs original Quality plus S3, S1, S2, S4. Check Quality, correct output lengths, errors/timeouts, utilization on both cards, memory and startup. Run the unchanged same-session FP16 baseline before drawing a final-score inference.

Allow **20–40 warm minutes** for initial Quality work and a repeat, **6–10 min** per S2 screen, **6–8 min** per S1, **4–6 min** per S4, and **19–30 min** per full run. Cold dependencies, weights and JIT add time. Save the comparison CSV, each diagnostic ZIP and its sidecar from `/kaggle/working/h6_diagnostics`. Add existing ZIP, directory or CSV paths to `RECOVERY_SOURCES` after attaching saved output in a later session. [Full profile matrix and gates](experiments/H6_optimization_plan.md)

## After a stable Quality result

| Rank | Hypothesis | Compare and stop condition | Risk and cost |
|---:|---|---|---|
| 1 | Correct token pressure can improve S2 admission and load distribution | Test H6.7 vs H5.7 and H6.8 vs H5.5 for attribution when their Quality gates pass. If the frozen n-gram arms fail Quality, create one equivalent opt-in change on the new cleared stack. Inspect actual KV, spill, queue, decode, and good completions. Require reproducible improvement with intact S1/S4 and no new request failures. | Low engine compatibility risk, medium scheduling risk. One matched S2 screen per arm plus loaded checks. |
| 2 | A different precision/topology can trade larger context capacity for better Quality or throughput | Prioritize H6.6 and H6.5. Use H6.9 to test AWQ TP2 only if a larger shared cache or numerical decomposition is worth evaluating. Compare on the same pair and measure PCIe communication. | Medium kernel, throughput and memory risk. Quality first, then paired S2 and loaded screens. |
| 3 | Long-context scheduling or a leaner kernel can reduce S2 decode/queue pressure | Profile ordinary mixed requests first. Choose one of prefill interval/chunk scheduling, same-weight Turing linear backend, or graph sizing only if traces show a plausible bottleneck. Stop when E2E and qualifying completions do not improve. | Medium risk. Profiling plus one matched screen and a Quality repeat. |
| 4 | Compressed KV or alternate FP16 attention can improve service time or effective capacity | Probe pinned SM75-eligible per-head INT8 KV or FLEX_ATTENTION separately, after confirming load, real kernel dispatch, long-context semantics and Quality. Capacity alone already regressed S2 once. | High numerical/performance uncertainty. Startup and Quality, then S2 and S1/S4. |
| 5 | A compatible draft can improve S3 and loaded goodput | Keep K2 as the measured reference. Defer deeper n-gram after K3 tied K2. EAGLE3, small drafts and dynamic speculation need proof of anonymous availability, independent provenance, FP16 math, SM75 runtime and memory fit. Compare loaded verification overhead before promotion. | High compatibility and Quality risk. Runtime proof, S3, loaded scenarios and repeated Quality. |

At H4.7, one extra S2 good completion is worth about **1.215 score points** with other terms fixed. S1 has the largest proportional weight. S3 has diminishing returns and S2 has a hard offered-count cap. Use these tradeoffs to choose hypotheses, then remeasure the whole stack. Avoid repeating greater batch size, 48/64 sequences, higher KV targets, static cap 10 or deeper n-gram without new evidence identifying a relevant limit. [Official sensitivity and headroom](experiments/H4_diagnostic_report.md#scorer-sensitivity-and-limits) · [Pinned kernel and draft investigation](experiments/H6_quality_and_runtime.md)

Freeze the best stable build after each meaningful advance. Continue past +30 and +50 while measured opportunities remain. Qualify the complete combined profile on Quality, all scenarios and a cold anonymous launch. Keep the previous passing reference and FP16 fallback. Stop individual branches on reproducible regressions, failure of a gate, or exhausted justified GPU budget.
