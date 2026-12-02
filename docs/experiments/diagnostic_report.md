# Repeat diagnostic report

The repeated dual AWQ run is the H2 historical control. Its score is +0.0 on both references. FP16 TP2 scored +11.1 against the published reference. Dual AWQ cleared the same-session quality gate exactly and met the GPU utilization check. S4 was the largest loss at 26.00 good requests/min versus 56.00 for same-session FP16. S2 was the secondary loss at 2.70 versus 3.60.

Use H2.0 to establish repeatability with collection enabled. Compare H2.1 against H2.0 on S4 before increasing its batch budget. Compare H2.4 against H2.0 on S2 and advance only if goodput improves without worse latency, errors or memory pressure. The new instrumentation and rerun environment can change CPU overhead. Report the new in-session instrumented control beside the archived control.

[Verified repeat results](H1_repeat_results.md), [raw log analysis](H1_raw_logs_analysis.md), [machine summary](diagnostic_summary.json), [comparison CSV](experiment_comparison.csv), [next session plan](H2_diagnostics_plan.md).
