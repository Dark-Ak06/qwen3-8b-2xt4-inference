# H5 archive diagnostics and Quality instability

## Verified evidence

I matched all ten H5-stage archives to their SHA-256 sidecars and checked ZIP CRC, the archived Git commit, the published baseline, and all nine original organizer hashes. The H4.7 S3 control was present in Downloads. I also reverified the historical H4.7 full archive. All ten H5-stage attempts used commit 17925181a3598492b6c8bddb206163f0a381ed41 and byte-identical 201-package freezes matching the older H4.7 reference. Benchmark runs used organizer seed 1 and unit scales. The historical full run at 9a84500289ac71965386edafa5b59f9472861ba8 replays to **+28.175522008241096** against the published baseline with **217/300 Quality**. The subsequent two Quality checks each scored **216/300**, below the 217 floor. H4.7 is a frozen historical pass with an unstable Quality margin. H5.7 remains a performance candidate. No H5 screen establishes an official score. [Frozen H4.7 reference](H4.7_reference.json) · [Organizer scorer](../../organizers/score.py)

| H5-stage archive | SHA-256 |
|---|---|
| H4.7-20261203T070345Z-fdfbfccf.zip | 92c20139c999a5eb9ab8840a0e067b6df57a120d317863f0dc78c069c0b726c5 |
| H4.7-20261203T073506Z-24c840d1.zip | 9a4d9ce345982993f7c2cade9b0b8199d9f610eeff4d8663a6f877996dc36195 |
| H4.7-20261203T093521Z-b5a43e36.zip | 170e7f77a8ff94fa2def31aea69c78e6c787242bc3834800d6255809ec357b9b |
| H5.1-20261203T072129Z-86cdc969.zip | b8f2f868db9c9299a0a861bb96ae587f7a8e2c9c7977012f867d82e3317b63aa |
| H5.5-20261203T075032Z-6ae8534d.zip | c94d4502a3470e5b8039bfad851159ca623e6e5d590f4244f3b7fe32f3860322 |
| H5.6-20261203T091937Z-37b245b8.zip | 5683d0cb24949fa52c0e1c750d2e79a872ef8473f97ff900df050b03e59578c0 |
| H5.7-20261203T075747Z-692a2c0e.zip | f8461ccac45046c25574bb1bed521121da6fd0173e0eb5e4c8858b15d6d61865 |
| H5.7-20261203T080821Z-070b72b4.zip | ca12ced107ed4171d6f10b6e1d70ea4aab2e4b0e3a95cb165a7508b933f682ed |
| H5.7-20261203T081310Z-9ca0930a.zip | ea4d0e822cd69f32ef6cb284c515244c74e2e4022d4cbfe663d274ee1ed43fba |
| H5.7-20261203T094057Z-a8090385.zip | e60c234eaaaef08bbdcc5972280ba33523254525b27d7f6a310f0e8b0df829be |

## Screening, latency and speculation

All eight screens had zero scorer errors, request timeouts and 429 retries. I replayed the unchanged organizer scenario statistics and classified each failed record in scorer order. Latencies use all successful in-window requests. Router and engine diagnostics can count a connection that was cancelled during teardown even if all organizer requests were recorded as successful.

| Attempt | Good / all | Good/min | TTFT p50 / p95 (s) | TPOT p50 / p95 (ms) | E2E p50 / p95 (s) | Misses |
|---|---:|---:|---:|---:|---:|---|
| H4.7 S3 | 24/26 | 4.80 | .3423 / .4843 | 23.88 / 27.43 | 12.595 / 14.469 | 1 late, 1 TTFT |
| H5.1 S3 | 24/26 | 4.80 | .3281 / .4852 | 24.79 / 27.48 | 12.917 / 14.382 | 1 late, 1 TTFT |
| H4.7 S2 | 28/64 | 2.80 | 140.941 / 254.954 | 1,590.66 / 2,196.50 | 230.797 / 276.989 | 36 E2E |
| H5.5 S2 | 28/64 | 2.80 | 133.101 / 245.314 | 1,595.22 / 2,141.25 | 221.318 / 263.184 | 36 E2E |
| H5.7 S2 | 29/64 | 2.90 | 132.229 / 245.008 | 1,505.46 / 2,371.70 | 222.810 / 270.459 | 35 E2E |
| H5.7 S4 | 149/159 | 74.50 | .5864 / 1.2342 | 104.35 / 172.80 | 29.737 / 55.150 | 10 late |
| H5.7 S1 | 285/317 | 71.25 | .7505 / 2.5729 | 99.97 / 136.49 | 24.232 / 44.815 | 32 late |
| H5.6 S1 | 281/313 | 70.25 | .7453 / 2.6798 | 102.19 / 139.59 | 24.332 / 45.029 | 32 late |

S3 and S2 comparisons each used one physical GPU pair and the same package freeze and scheduler limits. H5.7 S4 is the highest recorded project screen. The H5-stage set has no matched H4.7 S4 or S1 control. H5.6 4,096-batch S1 ran on a different GPU pair and allocated 41,984 KV tokens per replica, compared with 46,592 for H5.7 S1. Their results cannot isolate the batch budget. H5.7 S1's adaptive decision counters stayed at zero, making it effectively a requests-router observation under this load.

Prometheus deltas span the last pre-scenario scrape to the first after drain. Acceptance divides accepted tokens by drafted tokens. Position rates divide accepted tokens at each position by the number of drafts. In each observation the number of drafted positions equals configured depth times draft count.

| Attempt | Drafts | Drafted | Accepted | Accepted % | Positional accepts | Positional rates |
|---|---:|---:|---:|---:|---|---|
| H4.7 S3 | 10,044 | 20,088 | 3,255 | 16.20 | 1,845 / 1,410 | 18.37% / 14.04% |
| H5.1 S3 | 9,686 | 29,058 | 3,629 | 12.49 | 1,545 / 1,142 / 942 | 15.95% / 11.79% / 9.73% |
| H4.7 S2 | 3,043 | 6,086 | 406 | 6.67 | 285 / 121 | 9.37% / 3.98% |
| H5.5 S2 | 3,038 | 6,076 | 413 | 6.80 | 291 / 122 | 9.58% / 4.02% |
| H5.7 S2 | 3,034 | 6,068 | 415 | 6.84 | 289 / 126 | 9.53% / 4.15% |
| H5.7 S4 | 33,956 | 67,912 | 12,103 | 17.82 | 6,647 / 5,456 | 19.58% / 16.07% |
| H5.7 S1 | 58,665 | 117,330 | 22,162 | 18.89 | 12,048 / 10,114 | 20.54% / 17.24% |
| H5.6 S1 | 57,980 | 115,960 | 21,865 | 18.86 | 11,928 / 9,937 | 20.57% / 17.14% |

Depth three added 374 accepted S3 tokens while verifying 8,970 more drafted positions. Mean engine decode held at 11.369 → 11.378 s and client median E2E worsened by 322 ms. Capture grew from 7 s and 0.31 GiB per replica to 9 s and 0.34 GiB. This screen provides little evidence to spend GPU time on depths four and five before recovering Quality. The archives give verification counts and net latency. They do not measure verification GPU time separately. [Pinned speculation metrics](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/spec_decode/metrics.py)

## Replica workload, KV and VRAM

Paired values give replica 0 / replica 1. Prompt and output totals include completed requests after the nominal window. Engine peaks use five-second samples and GPU peaks use one-second samples in the scored or observed active interval, whichever finishes first. Available MiB is 15,360 less peak VRAM. All demand came from real workloads. S3 may leave one card idle. There were no engine preemptions except one on H5.5 S2 replica 0. Exact recomputed token counts are unavailable.

| Attempt | Routed requests | Prompt tokens | Output tokens | KV tokens/card | Peak KV % | Peak running / waiting by card | GPU activity % | Free MiB at peak |
|---|---|---|---|---:|---|---|---|---|
| H4.7 S3 | 26/0 | 8,919/0 | 13,312/0 | 41,984 | 2.29/0 | 1/0 and 0/0 | 99.60/0 | 2,925/3,031 |
| H5.1 S3 | 26/0 | 8,919/0 | 13,312/0 | 41,984 | 2.29/0 | 1/0 and 0/0 | 99.62/0 | 2,893/2,999 |
| H4.7 S2 | 31/33 | 110,708/115,531 | 1,743/1,764 | 46,592 | 96.97/99.17 | 13/29 and 13/31 | 94.62/99.70 | 2,119/2,119 |
| H5.5 S2 | 32/32 | 113,891/112,348 | 1,844/1,663 | 46,592 | 99.31/98.76 | 13/30 and 13/30 | 99.62/98.11 | 2,119/2,119 |
| H5.7 S2 | 32/32 | 114,031/112,208 | 1,881/1,626 | 46,592 | 99.86/98.21 | 14/29 and 13/29 | 94.88/99.63 | 2,119/2,119 |
| H5.7 S4 | 81/78 | 38,215/41,222 | 24,180/21,915 | 46,592 | 32.19/30.81 | 32/0 and 32/0 | 98.34/98.27 | 2,257/2,219 |
| H5.7 S1 | 156/161 | 132,835/131,930 | 40,324/40,631 | 46,592 | 28.61/25.86 | 17/0 and 17/0 | 99.58/99.58 | 2,115/2,149 |
| H5.6 S1 | 152/161 | 126,177/132,309 | 38,919/41,056 | 41,984 | 32.52/28.85 | 17/0 and 17/0 | 99.58/100 | 2,691/2,809 |

In S2, H4.7, H5.5 and H5.7 pooled mean queue/prefill/decode in seconds were **119.464/13.514/76.386**, **113.780/12.769/75.390**, and **113.169/13.343/76.138**. Every miss was an E2E beyond 207 s. H5.7 still fell below the published 3.3/min baseline and only one additional request cleared the cutoff. Long engine queues dominate despite high GPU activity, and zero preemptions in H4.7 and H5.7 show that preemption is unnecessary to produce these misses. Peak running remained far below the 32 cap. KV was effectively full under concurrent long contexts. Prefix hits were 3,712/0, 6,720/3,712 and 10,432/0 query tokens respectively. Fewer computed prompt tokens and better count balance can help, but cached reuse, routing order, prefill, and decode contention all affect the cutoff. The archives contain no hardware bandwidth trace. H5.7's S1 and S4 had no sampled engine wait and useful prefix-hit ratios of 68.7/68.5% and 48.2/49.1%, respectively.

### Why 55 output budgets were zero

Both H5.5 and H5.7 S2 archived **55/64 estimates of 8,192 prompt tokens and zero estimated output**. Prompt estimates ranged from 6,961 to 8,192. Every H5.5 and H5.7 engine prompt-histogram entry was above 2,000 and no more than 5,000 tokens. Mean was 3,535.0. The original requests asked for 30–79 completion tokens and all received the exact requested count. Both routing policies forwarded the body. This isolates the zero to the router's arithmetic. [Archived router source](https://github.com/Dark-Ak06/qwen3-8b-2xt4-inference/blob/17925181a3598492b6c8bddb206163f0a381ed41/server/router.py) · [Organizer loadgen](../../organizers/loadgen.py)

The archived estimator used four ASCII characters per token or two characters per token for an entire string containing non-ASCII characters, plus fixed chat overhead. It did not render the model's chat template, measure the actual pinned tokenizer output, or account exactly for tool metadata, template switches or context truncation. The heuristic hit the context upper bound and then subtracted its estimate from 8,192 before clamping the explicit generation budget. The router's metric erased positive decode work even though the engine had ample room. A correct workload estimate preserves an explicit positive output cap whenever the prompt length is uncertain, and uses context subtraction only with reliable length and limit information. Compare estimates with engine usage on independent permitted prompts and distinguish estimated occupancy from actual resident KV.

H5.7 S2's router reported 54 spills, 23 reroutes, four queue waits, peak queue four and no rejects. Only four requests had positive router waits, with a 151.7 ms maximum. Its fresh telemetry resolved 46,592 KV capacity on both cards, with sampled soft budgets from ~32.6K to 44.3K and minima of 16 soft slots. Estimated admitted tokens peaked at ~260.6K/~259.1K per replica, including pending engine work. These are neither resident tokens nor evidence of capacity breach. A router burst reached the soft gate, saturated a short wait queue, then spilled the majority via the hard slots. Correcting the estimator and comparing actual engine residence before changing thresholds will test whether soft limits prevent useful contention. Decision p95 was 448 μs with adaptation, 193 μs for token-only, and 414 μs on the requests control. This overhead is far below S2 engine queue time.

H5.7 S4 had seven reroutes, two waits of up to 150.3 ms, one spill and no rejects. S1 had zero movement by the adaptive gate. H5.7 Quality also had zero waits, spills, reroutes and rejections. Prometheus occupancy, budget, and activity fields are diagnostics for generic request-time control. They do not encode scenario identity.

## Quality instability

| Quality attempt | Correct / 300 | Math / code / facts correct | Router dispatches | KV tokens/card | Ready time | Configuration |
|---|---:|---|---|---:|---:|---|
| Historical H4.7 full | 217 | 91 / 72 / 54 | 150/150 | 46,592 | 60.2 s | Requests |
| Repeated H4.7 Quality-only | 216 | 90 / 72 / 54 | 145/155 | 41,984 | 180.8 s | Requests |
| H5.7 Quality-only | 216 | 90 / 73 / 53 | 148/152 | 46,592 | 143.7 s | Requests, adaptive on |

All three used the same pinned Qwen3-8B-AWQ snapshot `4da05a8edb55c6046cce958586c33b61da07bb79`, vLLM 0.34.0, model limits and two-token n-gram with 2–4 lookup. Both repeat runs used the same physical T4 pair and H5 commit. The historical full run used a distinct T4 pair and H4 commit. Each had 300 Quality responses with HTTP 200, zero exception tails, zero reported preemptions and no prefix-cache token hits during Quality. All used the same recorded seed 0 for the engine, greedy temperature 0, organizer default 32 Quality client concurrency, native EOS, thinking disabled, TRITON_ATTN, Marlin, FP16 activations and automatic FP16 KV, and FULL_AND_PIECEWISE CUDA Graphs. Their graph capture size lists match. Capture took 6/8/7 s per card, respectively, and used 0.31 GiB each. Startup memory profiles and compilation-cache histories differed. End-to-end Quality took ~90–92 s after active requests started.

The unchanged Quality script preserves public item order and stores each correctness flag and only the last 200 response characters. Comparing those records is sufficient to count differences and score changes. It cannot recover first-token differences or show that equal tails imply identical sequences. No question, response, item index or answer is retained here.

| Aggregate comparison | Changed tails, math/code/facts | Total changed | Incorrect → correct | Correct → incorrect |
|---|---|---:|---:|---:|
| Historical H4.7 → repeated H4.7 | 14/19/0 | 33 | 1 | 2 |
| Historical H4.7 → H5.7 | 13/20/1 | 34 | 2 | 3 |
| Repeated H4.7 → H5.7 | 11/13/1 | 25 | 1 | 1 |

Every correctness flip had a changed stored tail. Identical reported aggregate Quality in the two repeats masks two correctness flips and several other response differences. All runs had 199 responses with stored tails reaching the 200-character limit. Aggregate engine-generated token totals across Quality were 46,587, 46,634 and 46,397, respectively. The same seed and decoding contract did not guarantee identical generated text under these measured conditions. [Organizer Quality implementation](../../organizers/quality.py)

**Causal limits.** The archived H4-to-H5 changes kept the Quality request and engine startup argument contract, added the full package constraint, exposed equivalent lookup min/max values and changed experiment scaffolding and optional router adaptation. The H5.7 Quality gate observed no adaptive intervention. The repeats still varied in dispatch, compile history and profiled cache. The absence of recorded prefix hits makes reuse of cached prompt prefixes an unsupported explanation for these Quality changes. Enabled caching and different KV pools can still affect scheduling or memory layout. The traces do not join each full generation, logit margin, target/spec verification, graph replay mode and microbatch shape. AWQ rounding, FP16 ties, graph/eager kernel differences, speculative verification and batch execution remain testable hypotheses. The historical FP16 227/300 and no-spec H2.1 218/300 are useful controls. Neither measures the separate effect of quantization or speculation on these repeats.

**Quality-first isolation.** First preserve the frozen H4.7 run and compare repeated clean launches with the same workload protocol. Change only speculation to obtain an AWQ no-spec comparison, then test execution mode against its matching no-spec stack. A pinned single-replica or per-replica independent validation can test consistency using permitted held-out prompts and batch sizes. Compare FP16 TP2 and vetted alternative representations on the same permitted checkpoint lineage for a wider precision control. Record loaded kernels, graph mode, dispatch and launch memory for each comparison. Use aggregate counts and outputs on independently permitted validation data for development. Require repeat Quality ≥222–225/300 as a margin target before a performance finalist consumes full-run GPU time. A public pass or score is not a measurement of hidden Quality or the final same-session median.

## Comparison history

Every screen archive's comparison CSV holds only that attempt's row. The two Quality-only archives hold a CSV header and their Quality result in the structured summary. H5's notebook recomposed its Kaggle CSV from the current workspace's summaries and tracked historical rows. Separate sessions lost visibility into prior workspace paths, and Quality-only runs lacked a scenario row to display. Recover from verified archive summaries, identify experiment attempts individually, preserve Quality-only records, and export a persistent comparison across sessions. [Experiment comparison](experiment_comparison.csv)
