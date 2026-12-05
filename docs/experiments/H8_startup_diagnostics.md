# H8 startup and screening evidence

Four December 4 screening ZIPs at commit `0c68d94b74ed1f59c981b15df2a3b4183bd1c7f7` passed CRC and matched their SHA-256 sidecars, the original nine organizer hashes, and the published baseline bytes. All used the same pinned checkpoint and package freeze, seed 1, and unscaled time and clients. All four reached health and completed their selected scenario with zero errors, timeouts, or retries. [Archive manifest](../ARCHIVE_MANIFEST.csv) · [Comparison CSV](experiment_comparison.csv)

| Profile and scenario | Good requests | Goodput/min | E2E p50 | KV capacity | Preemptions | Speculative acceptance | Time to health |
|---|---:|---:|---:|---:|---:|---:|---:|
| H8.1 S2, 4,096 batched tokens | 32/64 | 3.20 | 212.883 s | 53,248 | 2 | 402/6,084 (6.61%) | 604.4 s |
| H7.3 S2, launcher defaults | 35/64 | 3.50 | 206.671 s | 55,296 | 0 | 401/6,090 (6.58%) | 216.2 s |
| H8.2 S2, 8,192 batched tokens | 33/64 | 3.30 | 206.712 s | 50,176 | 1 | 402/6,086 (6.61%) | 226.2 s |
| H7.3 S1, launcher defaults | 277/309 | 69.25 | 22.827 s | 41,984 | 0 | 26,574/103,472 (25.68%) | 196.2 s |

The three S2 screens used one GPU pair, Triton attention, the `CUSTOM,PYNCCL` all-reduce dispatch list, and n-gram K2. The logs confirm that H8.1 and H8.2 applied the requested batch limits. The larger batch arms had lower KV capacities, more preemptions and fewer good requests than H7.3 in these screens. No Quality or full score was measured. The H7.3 S1 control used a different GPU pair and selected only PyNCCL after the custom all-reduce P2P check failed.

## Startup timeline

| Attempt | Preparation observed | Weights load | Engine initialization | CUDA Graph capture |
|---|---|---:|---:|---|
| H8.1 S2 | Downloaded and installed the vLLM stack. Hugging Face reported 77 s fetching the weights and metadata. | 38.65 s | 151.96 s, including 33.95 s of compilation | 17 s and 0.70 GiB per rank |
| H7.3 S2 | Existing packages and cached checkpoint | 24.00 s | 146.05 s, including 32.87 s of compilation | 17 s and 0.70 GiB per rank |
| H8.2 S2 | Existing packages and cached checkpoint | 14.91 s | 164.40 s, including 32.89 s of compilation | 18 s and 0.70 GiB per rank |
| H7.3 S1 | Existing packages and cached checkpoint | 27.92 s | 120.23 s, including 0.40 s of compilation | 21 s and 1.68 GiB per rank |

The launcher includes package installation and checkpoint preparation in its health deadline. The H8.1 attempt recorded its first API-server log about six minutes after the run began, then initialized successfully in the remaining time. Its health time includes setup that later attempts reused. These archives contain no startup timeout and do not identify the stage of a separate stalled or failed launch.

The H7.3 S1 API logged `EngineDeadError` during SIGTERM teardown, nine seconds after the timed scenario ended. The scenario finished with all 309 requests reporting `ok`, and cleanup reported idle GPUs and free ports. The worker logs' FlashAttention 2 capability warning also appears in the other successful launches before they select Triton attention.

## December 5 startup fix

Two later H7.3 timeouts were reported, including a warm-cache retry after weight loading and compilation. The available ZIPs establish the successful timings above. The failing worker milestone is still unverified. Completing torch.compile does not complete engine initialization. vLLM still runs Triton kernel warmup, KV sizing and CUDA Graph capture before readiness. The archived PyNCCL-only pair completed that path with a warm AOT cache and larger graph memory than the other pair. [Pinned worker initialization](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py)

- **Packages.** Validate installed serving requirements and the reference constraint pins before reuse. A clean or stale environment gets one install for serving and benchmark packages.
- **Checkpoint.** Reuse the complete pinned FP16 snapshot without calling the Hub. A partial snapshot falls back to the pinned anonymous download. On Kaggle, the launcher can overlap checkpoint preparation with package setup if the notebook Python has a Hub client. A failed prefetch falls back to the isolated serving environment within the same budget.
- **Post-compile warmup.** The pinned vLLM default is four Triton startup compiler threads per worker. The FP16 TP2 launcher divides available CPUs across ranks, capped at four threads per rank. This gives two compiler threads per rank on the four-CPU competition host. It retains the warmup workload, graph capture, KV sizing and H7.3 serving settings. The cap addresses startup CPU contention without skipping warmup or moving work into scoring. [Pinned vLLM environment variables](https://docs.vllm.ai/en/v0.34.0/configuration/env_vars/)
- **Timing and failure evidence.** The managed FP16 TP2 startup stays within 840 seconds, including virtual environment setup. Logs show stage start and completion times. The archive records launcher-to-health and end-to-end time separately. Failed engine launches retain the last worker messages, shared-memory capacity and cgroup memory events where available.

The regression suite covers package reuse and installation, complete and partial checkpoint handling, prefetch fallback, deadline accounting, and the launcher argument contract. A new cold and warm Kaggle launch is still needed to measure the startup changes and determine whether the reported stalls recur. Keep the same scratch path, physical pair and profile for the warm retry.

## H8.5b FlashInfer startup failure

`H8.5b-20261205T105951Z-5f393bac.zip` passed CRC and matched its SHA-256 sidecar and all nine original organizer hashes. The attempt used commit `90bcb686508e6c9adf499e3980073a601b7a059e` and requested an S3 screen. Existing packages and the complete pinned FP16 checkpoint were ready after 1 s. The checkpoint log records reuse without a Hub request. Weights loaded in 9.97 s, AOT compilation completed on both ranks, and rank 0 reported 6.45 GiB available for the KV cache. [Archive manifest](../ARCHIVE_MANIFEST.csv)

Before warmup, vLLM advertised the TP dispatch list `FLASHINFER_PCIE_IPC,CUSTOM,PYNCCL`. During `warmup_flashinfer_pcie_ipc_allreduce`, FlashInfer 0.7.3 built its SM75 `pcie_ipc_comm` module. The final Ninja link command searched `/usr/local/cuda/lib64` and `/usr/local/cuda/lib64/stubs`. On both ranks the linker reported `/usr/bin/ld: cannot find -lcuda: No such file or directory`. Collective initialization failed before health, and the launcher exited after 176 s of the 840 s budget. The failure report recorded zero cgroup OOM events and 14 GiB of available shared memory. Cleanup found idle GPUs and free service ports.

The dispatch list reflects backend eligibility before the JIT build. This attempt produced no initialized KV capacity, S3 measurements or Quality result.

The H8.5b launcher now resolves the already loadable `libcuda.so.1` and checks CUDA driver initialization and compute capability 7.5 on both visible devices. It creates a private `libcuda.so` symlink to that driver under the existing launch cache and supplies its directory through FlashInfer's `FLASHINFER_EXTRA_LDFLAGS`. The runtime loader environment stays intact. The probe rejects toolkit stub paths and failed driver initialization. Its output is archived as `launch/cuda_driver.log` within the existing 840-second budget. [Driver initialization](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__INITIALIZE.html) · [FlashInfer 0.7.3 Ninja linker flags](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/cpp_ext.py)

The failed archive proves that NVCC produced an SM75 object, and the pinned PCIe IPC kernel uses CUDA IPC without a newer architecture gate. The Linux linker regression verifies the versioned runtime dependency and absence of an embedded runtime search path. The next H8.5b S3 run must still initialize the actual TP2 IPC workspace, report FlashInfer PCIe IPC first in TP dispatch, and complete S3. [FlashInfer PCIe IPC generator](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.3/flashinfer/jit/comm.py) · [Pinned vLLM workspace initialization](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py)
