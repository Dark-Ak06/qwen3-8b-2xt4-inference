# Project instructions

The project serves Qwen3-8B in a Kaggle inference competition. Optimize for the **highest reproducible official score** on Tesla T4 ×2. +20 is the qualification floor. Continue beyond +30 and +50 while controlled experiments show a worthwhile gain. Keep a reproducible reference and prioritize a reliable Quality margin before promoting performance candidates.

## Start here

- [Current state](docs/CURRENT_STATE.md) for the latest verified measurements and blockers.
- [Project context](docs/PROJECT_CONTEXT.md) for architecture, model pins, rules, and the exact scorer.
- [Roadmap](docs/ROADMAP.md) for the next Kaggle runs and promotion decisions.
- [Experiment history](docs/EXPERIMENT_HISTORY.md) and [archive manifest](docs/ARCHIVE_MANIFEST.csv) to check what already ran.
- [Machine-readable comparison](docs/experiments/experiment_comparison.csv) and [diagnostic reports](docs/experiments/) for underlying measurements.

## Hardware and competition constraints

- The measured environment is Kaggle Linux, two SM75 Tesla T4s with 15,360 MiB each, and four shared vCPUs. Keep router CPU use small. Validate an actual SM75 runtime path before adopting a kernel. The measured wheel and driver do not give T4 native BF16, FP8, or FlashAttention-2 support.
- Preserve the OpenAI request and response contract. Forward request parameters, stream bytes and usage unchanged. Keep cancellation, admission accounting, and backend-failure behavior correct.
- Use legitimate request-time information and generic runtime telemetry only. Prohibited optimizations include identifying benchmark scenarios or samples in serving, memorizing or hardcoding answers, using public or hidden evaluation data for training or calibration, generating dummy GPU load, skipping required generation work, and changing evaluation or generation semantics. Independently sourced, permitted prompts can support development.
- Full comparisons use one unchanged stack for public Quality and the entire unscaled S3, S1, S2, S4 sequence. Keep the official scorer, dataset revisions, seed settings and baseline logic intact. Record a screen as a screen. Verify ≥50% on each GPU in S1/S2/S4 using real load. S3 can use one GPU. The public startup target is ≤15 minutes, with the normal stack launcher bounded at 14 minutes.
- Everything required for an organizer run must resolve anonymously. Keep weights, model caches, raw archives, benchmark outputs, credentials, tokens and sensitive environment files out of Git.

## Integrity and validation

- Preserve all nine `organizers/` files byte-for-byte. Use `scripts.h2_experiment.verify_organizers()` to compare with the original Git blobs and compute SHA-256. Verify against any supplied organizer source ZIP when available. A mismatch blocks benchmark claims and requires investigation. Keep checksum gates enabled.
- Run the complete Linux CPU suite before publishing changes, plus `bash -n` for project shell scripts and compile notebook code cells. CPU mocks cover raw streams, usage, request budgets, cancellation, backends, admission, V2 estimation, environment bootstrap and artifact handling. Actual T4 support, performance and Quality require Kaggle measurements.
- Keep production defaults and existing reference profiles stable unless a requested change requires otherwise. H4.7, H5.7, H2.1 and stock FP16 TP2 are comparison points. H6 uses two fresh-engine Quality-only runs of at least 222/300 on the same profile and commit before performance screening. Aim for 225/300 or more and validate a finalist across clean sessions.
- Change one major variable per paired test, record exact flags, package versions, Git hash, hardware, effective backend and actual KV capacity, and retain failed attempts. Approve combined improvements only after an independent full run. Distinguish measurements, derived sensitivity, and hypotheses.

## Working loop

ChatGPT can help assess evidence and design the next comparison. Codex verifies supplied artifacts, implements opt-in profiles and CPU tests, and maintains the repository and documentation. The user runs GPU experiments on Kaggle and returns the diagnostic ZIPs and SHA-256 sidecars. Codex should initiate GPU experiments only when explicitly requested.

For a new attempt, read the history first, preserve the frozen control, and publish the smallest useful change. Use the current notebook and store its merged comparison CSV, ZIPs and sidecars outside Git. Import prior artifacts with `RECOVERY_SOURCES` or `scripts.experiment_history`. Update the history and current state when new evidence arrives. Commit and push when requested.
