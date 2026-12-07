# ACC-HD — reproducible code

Code for *"Adaptive Conformal Coverage for Uncertainty-Aware Handover Decisions under Distribution Shift in 5G-Advanced Networks"* (**ACC-HD**). The framework puts a calibration guard, per-service-class adaptive conformal candidate sets, and a confidence-aware HO / HOLD / CHO policy on top of a temporal target-cell predictor.

## Requirements
```
pip install -r requirements.txt
```
Python ≥ 3.10. The CPU is enough for every step; a GPU only speeds up training.

## Data (simulator)
3GPP TR 38.901 Urban-Micro (large-scale part: geometry, LOS/NLOS path loss, LOS probability, antenna pattern, shadow fading), 19 cells, Gauss–Markov mobility with specular reflection at the area edges, AR(1) shadowing with a fixed correlation of 0.98 per 0.1 s (not scaled with UE speed), a residual 1 dB fast-fading term, dynamic blockage (0.01 per step, 20 dB) and an A3-like serving-cell rule (label generator). Every learned model uses **level-preserving features** (default `UA_FEATURES=rawdb`):
- the RSRP of every cell relative to the serving cell (dB);
- the SINR (dB);
- the serving-cell one-hot.

The radio features are standardised with one mean/std per feature type, pooled over cells and fitted on the training split of the same dataset only.

**Data seed = model seed.** Seed *s* trains and is evaluated on its own, independently generated UE population (data seed *s*), so the seed-to-seed spread includes the UE population. One command builds all seeds (≈1 min per seed on one CPU core):
```
export UA_PROFILE=full                     # 90 source UEs, 30 UEs per shift scenario, 600 s, stride 2
export REV_DATA_ROOT=data_seeds
REV_ZSCORE=1 python experiments/revision_build_data.py $REV_DATA_ROOT 0 1 2 3 4
```
This writes, per seed, `seed<s>/` (model inputs), `seed<s>_rawdb/` (unstandardised), and with `REV_ZSCORE=1` `seed<s>_zscore/` (features of the submitted version; used only to diagnose the previous 3GPP baseline), plus `data_manifest.json` with the SHA-256 of every file. The reference fingerprints of the data used in the paper are shipped in `data/` (`data_fingerprint.json` for seeds 0–4, `load_fingerprint.json` for the load study). On another platform, check a rebuilt dataset with
```
python experiments/revision_build_data.py $REV_DATA_ROOT --check data_fingerprint.json 0 1 2 3 4
```
Labels, service classes, UE ids, serving cells, decision steps, raw RSRP/SINR and trajectories must match bit for bit; the standardised features must match within 1e-4, because float32 rounding of the standardisation differs between numpy builds (observed: at most 8e-6 between numpy 2.1.3 and 2.5.3, with every other array identical). Each scenario folder holds `<split>.npz` (model inputs and replay signals), `<split>_raw.npz` (raw RSRP for the measurement-based baselines) and `<split>_traj.npz` (per-UE trajectories, the environment of the DDQN baseline). The source scenario `urban` is split by UE into train / val / calib / test, so no UE appears in two splits. The shift scenarios `vehicular_fast`, `high_blockage` and `non_stationary` are test-only. `<data dir>/data_dictionary.md` describes every field.

## Hyper-parameters
```
python experiments/revision_hpo.py $REV_DATA_ROOT/seed0 results/metrics/hpo_best.json
```
Optuna TPE, 30 trials, median pruning, objective = validation macro-F1 of the deployed model (cross-entropy GRU), on the train/val splits of data seed 0 only. The selected configuration is used unchanged for every seed. The record used in the paper is `results/metrics/hpo_best.json` (trials, search space, platform); `notebooks/hpo_study.ipynb` reruns the search on a GPU with the seed-0 train/val files. The test splits are never used for selection. Policy thresholds, the online-conformal configuration and every handover trigger are selected on the validation split of each seed.

## Main study
```
export REV_OUT=results/revision UA_HP_JSON=results/metrics/hpo_best.json
UA_SEEDS=0,1,2,3,4 REV_B2_SEEDS=0,1,2,3,4 REV_INT8=1 python experiments/revision_dump.py
python experiments/revision_analysis.py      # coverage, KPIs, baselines, matched controls, cap, drift, INT8
python experiments/revision_fairness.py      # equal trigger tuning for every method, oracle reference
python experiments/phase0_cho_coverage.py    # CHO list vs size-matched RSRP list and model top-k
python experiments/revision_table4.py        # Table 4 comparators (temperature, MC-dropout, ensemble, evidential, focal, B1)
python experiments/revision_reference_stats.py
python experiments/revision_score_dependence.py   # lag-1 autocorrelation and between-UE share of the scores
python experiments/revision_extra.py              # returns within 5/10 s, A3 with multi-cell CHO lists, coverage with T = 1
python experiments/revision_static_vs_online.py   # static vs online sets per class and scenario (Table 6, Section 5.7)
UA_SEEDS=0 REV_COST_ONLY=1 python experiments/revision_dump.py   # re-time with the selected configuration (Table 15)
python experiments/revision_figures.py
```
The deployment cost is timed after `revision_analysis.py`, because the thresholds and the online-conformal setting it times are selected there (`tables/analysis_meta.json`); run it on an otherwise idle machine.
Tables are written to `$REV_OUT/tables/*.csv`, figures (600 dpi) and their plotted numbers to `$REV_OUT/figures/`.

Execution model of the handover replay (`metrics/ho_execution.py`, instrumented copy `metrics/ho_replay_detail.py`): a committed conditional handover prepares the cells of the candidate list; it succeeds if a prepared cell becomes servable within the arrival window, and the UE then executes towards the prepared, eligible cell with the highest measured SINR at the execution step (`causal_landing`). The future label is never used by the replay.

B2 (`baselines/b2_dqn_env.py`) is a Double DQN trained in a trajectory environment: its action changes its own serving cell, the next state is recomputed relative to that cell, and the reward is the measured RSRP of the chosen cell (relative to the strongest cell) minus a handover cost.

Confidence intervals: (seed, UE)-cluster bootstrap, stratified by seed (UEs are resampled within every seed; UE populations differ between seeds), Holm correction across comparisons.

## Backbone study (Table 5) and load study (Table 13)
```
for b in gru mlp transformer; do REV_BACKBONE=$b UA_SEEDS=0,1,2,3,4 python experiments/revision_dump.py; done
for L in 0.2 0.5 1.0; do REV_LOAD=$L UA_SEEDS=0,1,2,3,4 python experiments/revision_dump.py; done
REV_SUB_ONLY=1 python experiments/revision_analysis.py
```
Each (load, seed) pair builds and standardises its own dataset under `$REV_DATA_ROOT/load_<L>/seed<s>/`.

## Notebooks
`notebooks/main_study.ipynb` (data, stages A–E, Table 4, every analysis and figure), `notebooks/backbone_study.ipynb` (Table 5), `notebooks/load_study.ipynb` (Table 13) and `notebooks/hpo_study.ipynb` run end to end on a GPU runtime: each builds the data, checks it against the shipped fingerprints, and writes one archive with the tables, figures, logs and a platform record.

## Reproducibility
- Seeds 0–4 are fixed (data and model), and the splits are UE-disjoint.
- Every table is produced on a single platform, stated in the manuscript.
- Numbers can differ slightly across platforms because of floating-point nondeterminism.

## Optional switches
| Switch | Effect |
|---|---|
| `REV_LATE_FAIL=1` | Exploratory "too-late" failure rule (off by default; not used in the paper) |
| `UA_FEATURES=zscore` | The per-cell, per-UE z-scored features of the submitted version, kept for the baseline diagnosis only |
| `REV_QUICK=1` | Code check with reduced grids (not for results) |

## Naming
`models/evidential_gru.py` is the evidential-head ablation of Table 4. ACC-HD itself is the shared cross-entropy GRU (`baselines/uq_baselines.py`), plus the calibration guard, the calibration and conformal layers (`models/calibration.py`, `models/conformal.py`) and the policy (`models/policy.py`). `experiments/revision_raw_signals.py` is superseded: the dataset builder now stores the raw signals directly.

## Tests and number traceability
- `python -m pytest tests` (20 tests): finite-sample split-conformal threshold (k-th order statistic, k = ⌈(n+1)(1−α)⌉, q = +∞ when k > n, ties), prediction-set rule, marginal coverage under exchangeability, ECE, the delayed-label rule of the online update, the handover replay (timely handover, RLF and re-establishment, minimum-time-of-stay rule, ping-pong counting, causal CHO landing), the temperature guard, the A3 baseline on measured RSRP, UE-disjoint splits, the mobility reflection, the DDQN environment (state = dataset features; the action changes the state), and the stratified bootstrap.
- `python tools/traceability.py <redline.docx> <run_dir> <out.md>`: recomputes every checked manuscript value from the result CSVs and reports OK/MISMATCH per value, and lists every number in the text that has no registry entry.

## Figure fonts
Figures are drawn at their printed size (at most 5.4 in wide) with TeX Gyre Pagella, a free Palatino-style typeface; the font files are in `plotting/fonts/` under the GUST Font License (`plotting/fonts/GUST-FONT-LICENSE.txt`).
