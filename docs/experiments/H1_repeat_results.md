# H1 repeat control

The supplied `first_gpu_session.zip` is the repeated run, identified by its completed session `20261202T055229Z-b8b4b628` and commit `d4a02435390bf49e66671bf24f9ea5d544fb8a70`. ZIP CRC passed. The file is 228,742 bytes and its SHA-256 is `738fedebca1d3e3af7d88b776ac1fdd92988d38e816d0fd5c60e4e55a08a9877`. The archive stays in its supplied location. No separately identified archive from the original GPU session was supplied. The earlier attempt inside this ZIP has only startup diagnostics and belongs to the repeat.

Both full runs used seed 1 and unit time and client scales. I ran the original `organizers/score.py` functions on the archived inputs with both published and same-session baselines. I cross-checked the nine organizer hashes before and after the run against the local files.

All ten files in the archive's repository hash inventory match the corresponding Git blobs at the recorded commit.

| Run | Quality | Published-reference score | Same-session score | S1 good/min | S2 | S3 | S4 | Seconds to health |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 TP2 | 227/300 (75.67%) | +11.1 | Reference | 55.25 | 3.60 | 3.20 | 56.00 | 490.3 |
| Single AWQ | 218/300 (72.67%) | — | — | — | — | 4.00 | — | 147.1 |
| Dual AWQ | 218/300 (72.67%) | +0.0 | +0.0 | 65.75 | 2.70 | 4.00 | 26.00 | 81.2 |

The published quality floor is 72.33% (217/300). The measured same-session FP16 floor is 72.67% (218/300), so dual AWQ passes by equality. The 74% target is 222/300. AWQ lost three correct answers in each source relative to FP16. Single and dual AWQ produced identical aggregate per-source accuracy. Dual AWQ recorded one S1 timeout and zero scoring errors. S1/S2/S4 had average utilization above 50% on both GPUs. Dual S3 used GPU 0 almost continuously, with GPU 1 at 0% utilization.

The repeat used two SM75 Tesla T4s, 15,360 MiB each, driver 580.178.04, four available vCPUs, Python 3.13.16, vLLM 0.34.0, Torch 2.14.0, Triton 3.8.0 and Transformers 5.22.2. Its earlier aborted attempt shows the same GPU UUIDs, Python, driver and repository file hashes. Available scratch/output space changed slightly. That attempt shows `ensurepip` failing, successful virtualenv creation with pip 26.3, and a `sitecustomize` warning about missing `wrapt`. The warning also appears in completed logs. The cause of the first aborted launch is unresolved because there is no terminal exception or exit status in its startup log.

See [raw log analysis](H1_raw_logs_analysis.md), [summary](diagnostic_summary.json), and [comparison data](experiment_comparison.csv). The startup measurements had different package and weight cache states.
