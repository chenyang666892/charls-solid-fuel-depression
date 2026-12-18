# Analysis code and derived summary outputs — v5.2.1 (2026-12-18)

This package accompanies the manuscript *Household solid cooking fuel use across survey waves and depressive symptoms among middle-aged and older adults in China: a cohort study using CHARLS 2011–2023* (BMC Public Health submission, v5.2).

**Authors:** Huifei Kong, Xiaoli Qian, Yihua Ni, Jiabing Wang, Chenyang Ma, Longfang Jiang

## Important: data access
CHARLS individual-level data are **not** included and cannot be redistributed. CHARLS microdata are available to registered researchers from the China Health and Retirement Longitudinal Study (https://charls.pku.edu.cn/), subject to its access terms. This package contains only analysis scripts, summary result files (for example JSON estimates, SEs, CIs and counts), and consistency reports — no individual-level records.

## Contents
- `scripts/` — data-preparation, main analysis, sensitivity, figure and consistency scripts.
- `derived_summaries/` — numeric summaries used to populate manuscript tables/figures (`s1_results.json` … `s4_*.json`, `p2_descriptives.json`).
- `checks/` — v5.2 consistency report (278 checks after de-duplication and 2026-12-18 revisions) and JSON.
- `DATA_STATEMENT.md` — data provenance and permitted reuse.
- `LICENSE` — MIT licence for the code.

## Environment
Python 3.9 (numpy, pandas, scipy, statsmodels 0.14.6, lifelines 0.30, patsy, matplotlib), R (geepack) for selected cross-checks. Multiple imputation was run with m=20 and seed `20261217 + k`; see `s1_mice_prep.py` and the manuscript Methods.

## Run order (after obtaining CHARLS data under its access terms)
1. `build_charls_solid_v4.py` (and `build_v4_cov_extra.py`, `build_part3_incident.py` where indicated in their headers) — build the 2011–2023 analytic file (69,592 records/16,515 participants) and the first-detection data.
2. `s1_main_models.py`, `s1_mice_prep.py`, `s1_mice.py` — primary GEE models, sequential models, and multiple imputation (MICE). `s1_geepack_check.R` (R, CHARLS_BASE) re-fits the primary M0 GEE with geepack as an independent cross-check (beta 0.3839, SE 0.0554, n=69,592).
3. `s2_exposure.py`, `s3_part3.py` — exposure-type analyses and first-detection cohort models.
4. `s4_figures.py`, `s4_rcs_figure.py` — prior-wave and RCS figures; sensitivity JSONs in `derived_summaries/` were produced by the S4 analysis steps.
5. `s7_figures_v51.py` — final v5.1/v5.2 figures (`figures_v5_1`).
6. `calc_p2_descriptives.py` — P2 descriptive statistics (follow-up span, cities/provinces, CES-D-10 ≥10 counts, missing-CES-D comparison).
7. `s6_consistency_check_v51.py` / `s8_consistency_check_v52.py` — numeric consistency checks. Set `CHARLS_BASE` and `CHARLS_RAW_ZIP` as described under Notes before running.
8. `step3_redo.py` — ancillary IPCW/sensitivity preparation (baseline-predictor weights; the manuscript's time-varying IPCW is produced by `s3_part3.py` and stored in `s3_results.json[IPCW_tv_model]`).

## Output mapping
- Primary continuous GEE and binary models → `derived_summaries/s1_results.json`; manuscript Table 2 / Table 3.
- Exposure definitions and prior-wave exposures → `s2_results.json`, `s4_cumulative_results.json`, `s4_cumulative_adjust_current.json`.
- First detection → `s3_results.json`.
- Weighting/equal-weight/attrition summaries → `s4_equalweight.json`, `s4_weight_sensitivity.json`, `s4_missing_by_exposure.json`.
- Restricted cubic spline → `s4_rcs_results.json`; Figure S2.
- Table 1 counts → `table1_stats_20261217.json`.
- P2 descriptives → `p2_descriptives.json`; Supplementary Table S10 and Results text.

## Notes
- Historical checkers: `s5_consistency_check.py` (v5) and `s6_consistency_check_v51.py` (v5.1) refer to their archived submission folders (`submission_v5_20261217`); they are kept for provenance only. The current consistency check is `s8_consistency_check_v52.py`.
- Scripts read paths from two environment variables and contain no personal paths: `CHARLS_BASE` (the directory holding the analytic CSV/JSON files; default `.`) and `CHARLS_RAW_ZIP` (the CHARLS raw ZIP file; default `charls_raw.zip`). All scripts (build, models, figures, consistency checks) use the same two variables. Scripts require the CHARLS release used in the manuscript (2011–2023, Wave 6, 2021–2023), which is not supplied here.
- Additional outputs: `flow_counts.json` (build flow counts), `step3_ipcw_baseline_meta.json` (auxiliary baseline-predictor IPCW metadata).
- rev. 2026-12-18: scripts made fully path-portable; `s3_results.json` E-value keys renamed/add primary OR E-value; `build_part3_incident.py` now also writes `charls_part3_incident_2.csv`; `s8` checks de-duplicated (278/278 pass). No estimates changed.
- Public repository: https://github.com/chenyang666892/charls-solid-fuel-depression (release v5.2.1, 2026-12-18; release v5.2, 2026-12-17 is superseded).
- Repository DOI: **not yet minted**. This folder is prepared for deposit (e.g., Zenodo); after deposit, cite the repository name, version, DOI and URL in the manuscript Data Availability statement.
