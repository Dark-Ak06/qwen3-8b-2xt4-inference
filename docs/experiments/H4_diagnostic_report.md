# H4 results and passing H4.7 reference

## Archive and reference verification

All 11 distinct H4 ZIPs passed CRC and matched their supplied SHA-256 sidecars. The extra H4.6 S2 ZIP is byte-identical to its counterpart. The archives all record commit 9a84500289ac71965386edafa5b59f9472861ba8, organizer seed 1, unit time and client scales, the original baseline, and all nine expected organizer hashes. I recomputed the original scorer's scenario statistics from each `run.json` and replayed the full H4.7 scorer with its public Quality. No score is attributed to an isolated scenario. There were no scoring errors in any archive. Timeouts appear in three screens.

| Attempt | SHA-256 |
|---|---|
| H4.0 S2, fd82c8f7 | f5837c2aa741ca02dadad6da297add3e0b67357461c475587ea633998f4062df |
| H4.0 S3, cba3e214 | 9b9ebc27ce6bb1621082ae49e77d31ec666e5760c0de718f3ce9116c5aaa15a0 |
| H4.1 S2, 8dac24ab | c6852e05fc9676d5a307bed9a5f3ee60ccbd5977ce4cbbb3f827b32b836b5e8d |
| H4.6 S2, 985ce944 | 1fbae9a2d0b455cd6dc2f0ca3d1ae8ecb9e9cc8788b8553fd393cac65cccdb6f |
| H4.6 S4, 93bc9f63 | 2b144d39affd4429ef4018159c1d64d64dad47546fd1c1006f5f379997f2a3dc |
| H4.6 S1, 3fd161b3 | 79ff6e7ed31f26af1c53f153c7da98f988d4fe0e59ccf125259f1507ef226c6f |
| H4.7 S3, 35ab93e3 | 4ee6adb71c0fb23e98baa1ac5c623c5baa5f6bf20f1ab1ada2e3bd10e8dd7187 |
| H4.7 S1, deb0759c | 901f6fbca4221bc83cdc92e429f4b800f93716bcec1c7aea6db5ffbbd42ed822 |
| H4.7 S4, 39c9e367 | 80c9c2d6b4f1b4a78596814fed5cfd15de12adfae2129b19bb3f18586d5f78cb |
| H4.7 S2, 48fa4beb | 54fbde52bdbe1d3076e85fc886cf40df2b87c30322b4924ff3ef5e3fb1ab9dae |
| H4.7 full, 1485867e | 5323fcfe44b44b6880a2d84c11f33fb8413fec2383ff881a74e740b06785de07 |

**H4.7 full reproduced +28.1755220 (+28.2 printed), above the published-baseline pass threshold of +20.** H2.1 was +18.6906725. H4.7 gained 25 good S1 requests and five S3 requests, with S2 and S4 goodput unchanged. The full run had no request errors, timeouts or retries and cleared the local per-card utilization check. Quality was exactly **217/300 (72.33%)**, the public cutoff. This is a passing published-baseline reference on one session. The organizer's final median with same-session FP16 and hidden Quality remains unmeasured. Preserve the H2.1 and FP16 fallbacks.

The frozen artifact preserves H4.7's runtime version and actual launch arguments, including dual TP1 AWQ FP16 activations, Marlin, TRITON_ATTN, 32 sequences, 2,048 batched tokens, .90 memory target, prefix caching and chunked prefill, the requests router, no static active cap, and prompt-lookup n-gram with two draft tokens and lookup size 2–4. It records archive and member hashes, the checkpoint revision, both actual launch profiles, measured metrics and the complete 201-package inventory. The engine tokenizer uses the model snapshot. The organizer load generator resolves the base tokenizer by model name, and the exact resolved tokenizer revision is unavailable from these archives. The constraint file fixes versions for installed dependencies without pinning wheel hashes or freezing the Kaggle system image. [Frozen manifest](H4.7_reference.json) · [Reference configuration](../../configs/experiments/H4.7.json) · [Package inventory and constraints](../../configs/locks/h4.7.txt)

## Goodput, latency and SLA misses

Latencies are organizer p50/p95 over successful in-window requests as reported by the scorer. The miss columns partition the full record set in scorer order. An otherwise successful completion beyond the window counts as late before applying latency thresholds. A timeout loses goodput and carries zero scoring error penalty.

| Attempt | Good / total | Good/min | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | E2E p50 / p95 (s) | Late / TTFT / TPOT / E2E / timeout |
|---|---:|---:|---:|---:|---:|---|
| H4.0 S2 | 26/64 | 2.60 | 144.113 / 262.540 | 1,519.95 / 1,974.55 | 238.004 / 285.799 | 0 / 0 / 0 / 38 / 0 |
| H4.0 S3 | 20/21 | 4.00 | .3156 / .4419 | 29.03 / 29.46 | 15.154 / 15.501 | 1 / 0 / 0 / 0 / 0 |
| H4.1 S2 | 27/64 | 2.70 | 137.239 / 252.846 | 1,649.03 / 2,351.36 | 231.927 / 268.294 | 0 / 0 / 0 / 37 / 0 |
| H4.6 S2 | 30/64 | 3.00 | 144.007 / 263.911 | 1,342.03 / 1,758.26 | 221.602 / 287.248 | 0 / 0 / 0 / 34 / 0 |
| H4.6 S4 | 31/143 | 15.50 | 16.230 / 38.911 | 61.46 / 69.90 | 35.594 / 58.866 | 20 / 83 / 0 / 0 / 9 |
| H4.6 S1 | 20/263 | 5.00 | 12.057 / 16.527 | 77.06 / 85.43 | 31.247 / 44.253 | 20 / 211 / 0 / 0 / 12 |
| H4.7 isolated S3 | 24/26 | 4.80 | .3524 / .4678 | 23.98 / 27.12 | 12.582 / 14.382 | 1 / 1 / 0 / 0 / 0 |
| H4.7 isolated S1 | 279/311 | 69.75 | .7866 / 3.7728 | 101.12 / 139.81 | 24.663 / 43.966 | 30 / 0 / 0 / 0 / 2 |
| H4.7 isolated S4 | 143/153 | 71.50 | .5705 / 1.7059 | 114.01 / 182.62 | 31.336 / 57.593 | 10 / 0 / 0 / 0 / 0 |
| H4.7 isolated S2 | 26/64 | 2.60 | 141.710 / 258.544 | 1,634.29 / 2,205.97 | 235.332 / 287.492 | 0 / 0 / 0 / 38 / 0 |
| H4.7 full S3 | 25/26 | 5.00 | .3109 / .4541 | 23.94 / 26.52 | 12.503 / 13.965 | 1 / 0 / 0 / 0 / 0 |
| H4.7 full S1 | 284/316 | 71.00 | .7514 / 2.5668 | 99.46 / 134.48 | 23.088 / 44.994 | 32 / 0 / 0 / 0 / 0 |
| H4.7 full S2 | 26/64 | 2.60 | 141.362 / 258.454 | 1,631.40 / 2,201.50 | 235.229 / 286.807 | 0 / 0 / 0 / 38 / 0 |
| H4.7 full S4 | 142/154 | 71.00 | .5674 / 1.3642 | 108.86 / 176.45 | 30.487 / 56.601 | 11 / 1 / 0 / 0 / 0 |

## Speculative decoding

I took per-replica Prometheus counter deltas from the last pre-scenario scrape to the first after drain. The full-run deltas exclude Quality and previous scenarios. A draft here is one observed verification. All archived n-gram deltas have exactly two recorded draft tokens per draft, so the position rates divide position-specific accepts by draft count. Overall acceptance divides accepted tokens by drafted tokens. Mean acceptance length includes a target token per verification. Position values are unconditional across verification steps. [vLLM 0.34.0 metrics definitions](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/spec_decode/metrics.py)

| H4.7 attempt | Drafts | Drafted tokens | Accepted tokens | Accepted pos 1 / pos 2 | Accepted % | Pos 1 / pos 2 % | Mean length incl. target |
|---|---:|---:|---:|---:|---:|---:|---:|
| Isolated S3 | 10,075 | 20,150 | 3,225 | 1,825 / 1,400 | 16.00 | 18.11 / 13.90 | 1.320 |
| Isolated S1 | 57,001 | 114,002 | 21,619 | 11,779 / 9,840 | 18.96 | 20.66 / 17.26 | 1.379 |
| Isolated S4 | 32,644 | 65,288 | 12,035 | 6,576 / 5,459 | 18.43 | 20.14 / 16.72 | 1.369 |
| Isolated S2 | 3,043 | 6,086 | 406 | 285 / 121 | 6.67 | 9.37 / 3.98 | 1.133 |
| Full S3 | 10,044 | 20,088 | 3,255 | 1,845 / 1,410 | 16.20 | 18.37 / 14.04 | 1.324 |
| Full S1 | 58,707 | 117,414 | 21,857 | 11,936 / 9,921 | 18.62 | 20.33 / 16.90 | 1.372 |
| Full S2 | 3,043 | 6,086 | 406 | 285 / 121 | 6.67 | 9.37 / 3.98 | 1.133 |
| Full S4 | 32,858 | 65,716 | 12,149 | 6,653 / 5,496 | 18.49 | 20.25 / 16.73 | 1.370 |

**Measured overhead and net effect.** Full S3 verifies 16,833 draft positions that do not yield accepted tokens. S1 verifies 95,557 such positions, S2 5,680 and S4 53,567. These are verification work indicators. The archives lack per-phase GPU verification kernel timing, so rejected token counts cannot be converted into GPU milliseconds. The first S3 no-spec and spec screens used the same hardware pair but different profiled KV capacity. Those runs show mean engine decode 14.661 → 11.330 s, client E2E p50 15.154 → 12.582 s, TTFT p95 .4419 → .4678 s and TPOT p95 29.46 → 27.12 ms. Full H4.7 S3 engine decode averaged 11.232 s. The net gain is real on the measured serial workload. The H4.7 full run's S4 TPOT p95 increased from 139.59 ms in H2.1 full to 176.45 ms, with identical 71.0 good/min. S2 TPOT p95 rose from 1,953.79 to 2,201.50 ms with identical 2.60 good/min. High-concurrency and long-context results do not show the same headroom as the serial screen.

**Tuning implication.** The first unmeasured step is three draft tokens, with 2–4 lookup sizes held fixed. Keep two tokens as the matched control. Test four and five only when the previous depth improves S3 goodput or repeatable latency at meaningful marginal acceptance. A later accepted position requires the earlier prefix to be accepted in that verification. The current position-2 rates, especially S2's 3.98%, argue against assuming larger depths will pay for themselves. New proposal lengths and schedules can change acceptance. Measure the marginal gain, S1/S2/S4 tails, and Quality before promoting a deeper graph. This is a hypothesis about new configurations and not measured position-3 to position-5 performance.

## KV capacity, per-replica workload and memory

Pairs are replica 0 / replica 1. Prompt totals count full input tokens including cached prefixes. Output totals and histograms include drained requests. In timeout screens, incomplete attempts may have no completed-request token histogram entry. Peak VRAM includes all samples from the archive's benchmark sampler, and free MiB is relative to 15,360 MiB per card. Five-second engine and one-second GPU samples can miss transients.

| Attempt | KV tokens per replica | Requests routed | Prompt tokens | Output tokens | Peak VRAM MiB | Free MiB at peaks |
|---|---:|---|---|---|---|---|
| H4.0 S2 | 44,032 | 31 / 33 | 110,708 / 115,531 | 1,743 / 1,764 | 12,649 / 12,645 | 2,711 / 2,715 |
| H4.0 S3 | 48,128 | 21 / 0 | 7,069 / 0 | 10,752 / 0 | 13,059 / 12,953 | 2,301 / 2,407 |
| H4.1 S2 | 48,128 | 32 / 32 | 113,891 / 112,348 | 1,844 / 1,663 | 13,221 / 13,225 | 2,139 / 2,135 |
| H4.6 S2 | 48,128 | 31 / 33 | 110,708 / 115,531 | 1,743 / 1,764 | 13,221 / 13,221 | 2,139 / 2,139 |
| H4.6 S4 | 48,128 | 72 / 71 | 31,700 / 36,153 | 20,081 / 18,542 | 13,075 / 13,099 | 2,285 / 2,261 |
| H4.6 S1 | 48,128 | 131 / 132 | 101,201 / 101,943 | 32,762 / 31,823 | 13,251 / 13,105 | 2,109 / 2,255 |
| H4.7 isolated S3 | 41,984 | 26 / 0 | 8,919 / 0 | 13,312 / 0 | 12,435 / 12,329 | 2,925 / 3,031 |
| H4.7 isolated S1 | 41,984 | 156 / 155 | 131,346 / 125,656 | 40,232 / 38,506 | 12,617 / 12,613 | 2,743 / 2,747 |
| H4.7 isolated S4 | 46,592 | 80 / 73 | 39,309 / 36,871 | 23,765 / 20,946 | 13,103 / 13,195 | 2,257 / 2,165 |
| H4.7 isolated S2 | 46,592 | 31 / 33 | 110,708 / 115,531 | 1,743 / 1,764 | 13,241 / 13,241 | 2,119 / 2,119 |
| H4.7 full S3 | 46,592 | 26 / 0 | 8,919 / 0 | 13,312 / 0 | 13,173 / 13,155 | 2,187 / 2,205 |
| H4.7 full S1 | 46,592 | 154 / 162 | 131,086 / 132,435 | 39,463 / 41,236 | 13,269 / 13,247 | 2,091 / 2,113 |
| H4.7 full S2 | 46,592 | 31 / 33 | 110,708 / 115,531 | 1,743 / 1,764 | 13,269 / 13,343 | 2,091 / 2,017 |
| H4.7 full S4 | 46,592 | 81 / 73 | 38,785 / 37,482 | 23,882 / 21,155 | 13,269 / 13,343 | 2,091 / 2,017 |

For full H4.7, mean GPU utilization 0/1 was **100.00/100.00% S1**, **91.67/99.65% S2**, **99.97/0.00% S3**, and **99.17/98.33% S4**. S2 averages use the observed active interval. Goodput still uses the fixed 600 s scoring window. Full H4.7 S2 hit 96.97/99.17% KV, peaked at 13/13 running and 28/31 waiting, and recorded zero preemptions. Mean queue/prefill/decode were 121.423/13.829/77.390 s. S1 used 29.44/26.82% peak KV with no sampled waiting, preserving about 67.91/68.38% prefix hit ratios. S4 used 30.95/33.15% peak KV with no sampled waiting and about 50.16/47.13% prefix hits. S2 prefix hits were 3,712/0 of 110,708/115,531 queried tokens. H4.7 full spans 7.15 GiB reported available KV and 46,592 allocated tokens per card. N-gram runs show 41,984 or 46,592 tokens at identical launch controls. No-spec runs show 44,032 or 48,128. Cold and warm launches and GPU pairs differ, so actual cache capacity is a measured comparison covariate. All runs used the same pinned AWQ snapshot, Marlin, TRITON_ATTN, vLLM 0.34.0 and automatic FP16 KV. The speculative graph occupied 0.31 GiB per replica and capture took 6–8 s. No-spec graphs used 0.11 GiB and 2–4 s.

**Static active cap 10.** In S2 mean queue rose from 124.527 to 127.630 s, while prefill fell from 13.348 to 11.804 s and decode fell from 74.903 to 65.487 s. TPOT p95 improved by 216 ms and four additional requests met the deadline. There were zero preemptions compared with three in H4.0, and both capped replicas reached a sampled 78.56% KV. KV capacity differed by 4,096 tokens, which limits attribution. S1 and S4 under the same cap had 11.062 and 19.746 s average engine queue and 7/7 and 23/22 peak waiting, respectively. Their p95 TPOT improved but TTFT p95 exceeded the SLO by 11.53 and 35.91 s. Hundreds of requests missed TTFT, and timeout counts were 12 and nine. This is direct evidence against a global cap of 10. A bounded adaptive policy must retain concurrency for balanced short-context arrivals and avoid moving a long wait into the router.

**Token-routing evidence.** H4.1 S2 reduced request skew to 32/32, prompt skew to 113,891/112,348, and mean queue from 124.527 to 116.571 s. It also shifted output work to 1,844/1,663 tokens, increased mean decode from 74.903 to 79.450 s, and produced one additional good request. H4.1 had 48,128 KV tokens at readiness versus 44,032 on its H4.0 control. That capacity change and a one-request margin are insufficient to establish a routing gain. The archived H4.7 counter replays likewise establish no causal benefit from mixing optimizations.

## Scorer sensitivity and limits

For a successful full run the official formula is
$S=\max(0,100[Q(1-E)\prod_i \max(G_i/B_i,0.1)^{w_i}-1])$.
The published $B_i$ in S1–S4 order are 54.5, 3.3, 2.2 and 55.0, with weights .35, .25, .20 and .20. The maximum score is uncapped in the code. The ratio floor .1 and score floor zero limit loss. S2 is bounded by 64 arrivals during a 600 s scoring interval, or 6.4/min. S3 is a serial client with a 300 s window and 512 output tokens per request. It has no configured upper request count or ratio cap. More completions require shorter request service, and its .20 exponent gives diminishing points per additional completion. S1 and S4 likewise have time and concurrency bounds rather than fixed upper good-count caps. [Organizer scorer](../../organizers/score.py) · [Workload runner](../../organizers/loadgen.py) · [Full formula and gates](H3_diagnostic_report.md#official-scorer-and-qualification)

From H4.7, holding all other terms fixed, the next good completion and threshold sensitivities are

| Scenario | Extra good/min per request | Next good request | +10% goodput | Good count for +30 | Good count for +50 |
|---|---:|---:|---:|---:|---:|
| S1 | .25 | +.158 | +4.348 | 296 (+12) | 446 (+162) |
| S2 | .10 | +1.215 | +3.091 | 28 (+2) | 49 (+23) |
| S3 | .20 | +1.009 | +2.467 | 27 (+2) | 55 (+30) |
| S4 | .50 | +.180 | +2.467 | 153 (+11) | 312 (+170) |

S3 would need an average of at most 5.45 s per successful serial request to reach 55 good completions by itself. Its measured full-run median E2E is 12.50 s. S2 at its mathematical maximum would give +60.549 with all other H4.7 inputs fixed. Its observed cap-10 screen's 30 good requests would correspond to +32.844 if reproduced in a single full run with the other results unchanged. These scenarios illustrate score leverage. They provide no measured combined score. At H4.7, a one-percentage-point increase in the overall scoring error rate costs 1.282 points before accounting for lost goodput. A failed Quality gate sets the score to zero.

## Quality reproducibility

H4.7 public Quality was 91/100 GSM8K, 72/100 CRUXEval and 54/100 TriviaQA. H2.1 full had 91/100, 74/100 and 53/100 respectively. The net loss of one answer leaves H4.7 exactly at 217/300, and one answer fewer would zero the score. A previous same-session FP16 measured 227/300, which would require 218/300 from its candidate. The archives do not distinguish numerical effects of n-gram verification, quantization, or ordinary runtime variation. N-gram target verification and greedy organizer requests provide a reason to expect equivalent semantics, while finite-precision kernels can still differ near logit ties. [Historical FP16 Quality](H1_repeat_results.md) · [Pinned speculation metrics](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/spec_decode/metrics.py)

First repeat frozen H4.7 Quality with the exact package constraints, revision, and archived graph configuration. Use a matched Quality-only comparison against no speculation and an independent permitted held-out set for numerical or alternate representation work. Track repeatability and aggregate outcomes across process restarts. A 74–75% target means 222–225 correct, five to eight more than H4.7. Preserve organizer generations and Quality data. Run full Quality and all scenarios on each finalist, verify the acceptable Quality margin, and use a fresh same-session FP16 reference when estimating final eligibility. The public passing archive remains the performance reference throughout these comparisons. [Comparison CSV](experiment_comparison.csv)
