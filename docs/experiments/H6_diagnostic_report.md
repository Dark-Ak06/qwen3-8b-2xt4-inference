# H6 Quality results

All six December 4 ZIPs passed CRC and matched their SHA-256 sidecars, the original nine organizer hashes, and the published baseline. Each completed the original 300-item public Quality evaluation with no recorded `ERR` answers. Their installed package freezes match the frozen H4.7 reference byte for byte. These are Quality-only attempts. [Archive manifest](../ARCHIVE_MANIFEST.csv) · [Comparison CSV](experiment_comparison.csv)

| Profile | Commit / T4 pair | GSM8K / CRUXEval / TriviaQA | Total | Actual KV tokens per engine | Minimum sampled free MiB across both GPUs |
|---|---|---:|---:|---:|---:|
| H4.7 AWQ n-gram K2 | `835aae9` / first | 91 / 74 / 53 | 218/300 | 41,984 per replica | 2,835 |
| H6.1 AWQ, speculation off | `835aae9` / first | 91 / 73 / 54 | 218/300 | 44,032 per replica | 2,773 |
| H6.5 stock FP16 TP2 | `835aae9` / first | 94 / 77 / 56 | 227/300 | 58,368 shared | 2,249 |
| H6.6 GPTQ W4A16 | `835aae9` / first | 90 / 66 / 56 | 212/300 | 44,032 per replica | 2,797 |
| H6.3 AWQ, compiled with CUDA Graphs off | `4e44cb0` / second | 91 / 72 / 53 | 216/300 | 44,544 per replica | 2,817 |
| H6.2 AWQ, eager | `4e44cb0` / second | 91 / 74 / 53 | 218/300 | 48,640 per replica | 2,255 |

H4.7 and H6.1 tied on the first pair, so removing n-gram alone gave no aggregate Quality recovery. Both sit exactly at the three-point limit versus that pair's 227/300 FP16 anchor. H6.6 loaded the pinned snapshot and used the expected Marlin W4A16 kernel and `TRITON_ATTN` on both GPUs. Its Quality missed the published 217/300 cutoff.

H6.3 completed after the nested enum parser fix. Its workers logged `CUDAGraphMode.NONE` and `CompilationMode.VLLM_COMPILE`. H6.2 applied eager on the same second pair and build, with both additional correct answers in the CRUXEval aggregate. Each arm ran once and actual cache capacity differed. These data give no evidence of a usable Quality margin from either execution mode. H6.5 was measured on the first pair, and the historical 227/300 anchor also comes from a separate session. Use the unchanged baseline on the candidate's host when a fresh control is needed.

Neither the completed AWQ execution controls nor the measured GPTQ checkpoint advances to H7 performance screening. H7 changes precision or adds request-local n-gram to the stock FP16 TP2 launch. The historical H4.7 full result remains +28.17552201 against the published baseline. [H7 matrix](H7_optimization_plan.md)
