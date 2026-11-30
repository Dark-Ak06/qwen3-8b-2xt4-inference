# Qwen3-8B Inference on 2x T4

## Overview
Inference server for `qwen3-8b` on 2x NVIDIA T4 (16 GB VRAM each, Turing `sm_75`, PCIe without NVLink, `fp16` without `bf16`/FP8).

## Hypotheses Log

| Гипотеза | Ожидание | Результат | Числа |
| :--- | :--- | :--- | :--- |
| Baseline на 2x T4 | Замерить базовый goodput по S1–S4, ошибки E и точность quality check | В процессе | S1: ..., S2: ..., S3: ..., S4: ..., E: ..., Acc: ..., Score: ... |
| Настройка параллелизма и батчинга под 2x T4 | Повысить goodput в S1 и S4 без просадки качества и при загрузке обеих GPU >= 50% | Не начато | — |

## Model & Weights
- Base model: `Qwen3-8B` (draft models if used: `Qwen3-0.6B` / `Qwen3-1.7B` only for speculative decoding)
- Source / preparation script: TODO (указать источник весов или путь к скрипту в `scripts/`)

## Third-Party Code & Licenses
- TODO (указать используемые движки/библиотеки и их лицензии)
