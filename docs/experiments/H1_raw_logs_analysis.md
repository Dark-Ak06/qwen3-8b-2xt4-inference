# Repeat log analysis

## Launch and correlation

Read the completed dual attempt's `launch/replica_0.log` and `replica_1.log`, `benchmark/active.env`, and `benchmark/scenario_timing.json` together. Engine timestamps align with the UTC window markers and expected request phases. The table uses samples from observed start through finish, including requests draining after the scoring deadline. GPU averages use the shorter scoring window and omit drain that extends beyond it. The logged rates are approximate interval averages. Boundary samples may include work from adjacent intervals.

Both replicas launched Qwen3-8B-AWQ revision `4da05a8edb55c6046cce958586c33b61da07bb79` in half precision with TP1, TRITON_ATTN, MarlinLinearKernel, chunked prefill and prefix caching. Actual model length was 8,192, sequence limit 16, batch budget 2,048 and GPU memory utilization target 0.90. Each profiled 7.16 GiB of available KV memory and 48,640 KV tokens. Server logs confirm the FP16 baseline was the organizer's separate TP2 launch. Its benchmark environment snapshot contains AWQ defaults and does not describe that server.

| Scenario | Replica | Scheduler samples | Running peak | Waiting peak | KV peak | Mean computed prompt tok/s | Mean generated tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| S3 | 0 | 31 | 1 | 0 | 2.0% | 22.8 | 33.9 |
| S3 | 1 | 0 | — | — | — | — | — |
| S1 | 0 | 25 | 16 | 1 | 25.8% | 154.6 | 146.9 |
| S1 | 1 | 25 | 16 | 1 | 26.2% | 150.0 | 150.4 |
| S2 | 0 | 28 | 14 | 28 | 99.1% | 382.1 | 6.2 |
| S2 | 1 | 28 | 14 | 30 | 99.6% | 412.6 | 5.5 |
| S4 | 0 | 13 | 16 | 16 | 19.4% | 154.3 | 168.9 |
| S4 | 1 | 13 | 16 | 16 | 17.3% | 151.0 | 165.1 |

## S4

At 06:49:19 replica 0 logged 16 running and 16 waiting with 16.7% KV use. At 06:49:29 replica 1 logged the same queue depth with 17.3% KV use. Each spent much of the scenario at its 16-sequence ceiling (9/13 and 8/13 samples). TTFT p50/p95 was 8.91/23.61 s versus 0.43/0.81 s for FP16. TPOT improved to 79/86 ms from 144/162 ms. This supports testing the running-sequence ceiling first. GPU utilization already averaged 98.76/98.17%, so the effect of larger batches on decode latency and throughput needs measurement.

## S2

The two KV peaks at 06:45:49 were 99.1% and 99.6%. The preliminary 97.2% reading appears later on replica 0 at 06:47:49. Neither replica reached 16 running requests in the sampled S2 intervals. E2E p50 was 233.6 s versus 192.4 s FP16, with TTFT p50/p95 of 140.63/255.80 s versus 142.43/263.09 s. TPOT p50 rose from 0.872 s to 1.633 s. Prefill heavily outweighed generation throughput, but aggregate logs cannot separate per-request queue, prefill and decode costs. Wider chunk budgets may improve prefill efficiency or worsen decode interference. High KV occupancy may still limit admission at larger budgets.

The logs contain no reported preemption or recomputation event. They lack Prometheus counters and explicit recompute accounting, so a zero recomputation count is unavailable. No precise routing counts per scenario can be recovered from untimestamped access lines. Scheduler samples and 0% GPU 1 utilization indicate S3 activity was concentrated on GPU 0. Both replicas worked in S1, S2 and S4. Final router counters were 432/414 attempts across the entire session, including quality and smoke calls, with zero rejections and one cancellation on replica 1. The cancellation is consistent with the one S1 timeout at the window boundary, though no request ID links those events.

Dual peak VRAM was 13,279/13,359 MiB. S1 utilization was 100/100%, S2 94.86/99.77%, S4 98.76/98.17%. The extra process and graph workspace for new limits has yet to be profiled.

Using adjacent timestamped engine lines to bound untimestamped chat response-header lines gives lower bounds of 20/0 (S3), 132/136 (S1), 0/0 (S2), and 75/80 (S4) for replicas 0/1. The S2 headers are too close to a window boundary to constrain by this method. These are response-header observations, not exact arrival or dispatch counts.
