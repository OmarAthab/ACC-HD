# ACC-HD — result tables

Result tables behind every number reported in the article (five seeds, run on the platforms stated in Section 5.1).

- `tables/` — summary and per-seed rows for every table and statement in Section 5 (CSV), the online configuration selected on validation, the selected policy thresholds (`analysis_meta.json`), the accepted temperatures (`temperatures.csv`) and the seed-0 feature standardisation (`feature_standardisation_seed0.json`).
- `p0/` — candidate-list coverage against size-matched lists (Table 10).
- `figures/` — the data plotted in Figures 1–6 (file names follow the scripts: `fig1_ece` = Figure 1, `fig2_reliability` = Figure 2, `fig6_selective` = Figure 3, `fig3_coverage_vs_size` = Figure 4, `fig4a_per_class_shift` and `fig4b_drift_stream` = Figure 5a and 5b, `fig5_ho_kpis` = Figure 6).
- `deploy_cost.csv` — latency, memory and energy estimates (Table 15).
- `logs/` — training logs of the DDQN baseline and run metadata.

To check the article against these files: `python tools/traceability.py <article.docx> results <report.md>` (from the code folder). The few entries that need the regenerated simulation data (split sizes) are checked only when the data builder has been run.
