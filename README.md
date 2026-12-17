# Analysis code and derived summary outputs — v5.2 (2026-12-17)

This package accompanies the manuscript *Household solid cooking fuel use across survey waves and depressive symptoms among middle-aged and older adults in China: a cohort study using CHARLS 2011–2023* (BMC Public Health submission, v5.2).

**Authors:** Huifei Kong, Xiaoli Qian, Jiabing Wang, Chenyang Ma, Longfang Jiang

## Important: data access
CHARLS individual-level data are **not** included and cannot be redistributed. CHARLS microdata are available to registered researchers from the China Health and Retirement Longitudinal Study (https://charls.pku.edu.cn/), subject to its access terms. This package contains only analysis scripts, summary result files (for example JSON estimates, SEs, CIs and counts), and consistency reports — no individual-level records.

## Contents
- `scripts/` — data-preparation, main analysis, sensitivity, figure and consistency scripts.
- `derived_summaries/` — numeric summaries used to populate manuscript tables/figures (`s1_results.json` … `s4_*.json`, `p2_descriptives.json`).
- `checks/` — v5.2 consistency report (283 checks) and JSON.
- `DATA_STATEMENT.md` — data provenance and permitted reuse.
- `LICENSE` — MIT licence for the code.

## Environment
Python 3.9 (numpy, pandas, scipy, statsmodels 0.14.6, lifelines 0.30, patsy, matplotlib), R (geepack) for selected cross-checks. Multiple imputation was run with m=20 and seed `20261217 + k`; see `s1_mice_prep.py` and the manuscript Methods.

## Run order (after obtaining CHARLS data under its access terms)
1. `build_charls_solid_v4.py` (and `build_v4_cov_extra.py`, `build_part3_incident.py` where indicated in their headers) — build the 2011–2023 analytic file (69,592 records/16,515 participants) and the first-detection data.
2. `s1_main_models.py`, `s1_mice_prep.py`, `s1_mice.py` — primary GEE models, sequential models, and multiple imputation (MICE).
3. `s2_exposure.py`, `s3_part3.py` — exposure-type analyses and first-detection cohort models.
4. `s4_figures.py`, `s4_rcs_figure.py` — prior-wave and RCS figures; sensitivity JSONs in `derived_summaries/` were produced by the S4 analysis steps.
5. `s7_figures_v51.py` — final v5.1/v5.2 figures (`figures_v5_1`).
6. `calc_p2_descriptives.py` — P2 descriptive statistics (follow-up span, cities/provinces, CES-D-10 ≥10 counts, missing-CES-D comparison).
7. `s6_consistency_check_v51.py` / `s8_consistency_check_v52.py` — numeric consistency checks. Set `CHARLS_BASE`, `CHARLS_PROJECT_ROOT` and `CHARLS_RAW_ZIP` as described under Notes before running.
8. `step3_redo.py` — ancillary IPCW/sensitivity preparation (see header).

## Output mapping
- Primary continuous GEE and binary models → `derived_summaries/s1_results.json`; manuscript Table 2 / Table 3.
- Exposure definitions and prior-wave exposures → `s2_results.json`, `s4_cumulative_results.json`, `s4_cumulative_adjust_current.json`.
- First detection → `s3_results.json`.
- Weighting/equal-weight/attrition summaries → `s4_equalweight.json`, `s4_weight_sensitivity.json`, `s4_missing_by_exposure.json`.
- Restricted cubic spline → `s4_rcs_results.json`; Figure S2.
- Table 1 counts → `table1_stats_20261217.json`.
- P2 descriptives → `p2_descriptives.json`; Supplementary Table S10 and Results text.

## Notes
- Scripts read paths from environment variables and contain no personal paths. Set `CHARLS_BASE` to the directory containing the analytic CSV files (for example, your `10_climate_scan` folder), `CHARLS_PROJECT_ROOT` for `build_v4_cov_extra.py` (the folder containing `10_climate_scan/`), and `CHARLS_RAW_ZIP` to the CHARLS raw ZIP file; default values are `.` and `charls_raw.zip`. Scripts require the CHARLS release used in the manuscript (2011–2023, Wave 6, 2021–2023), which is not supplied here.
- No outputs were changed after the v5.2 lock.
- Public repository: https://github.com/chenyang666892/charls-solid-fuel-depression (release v5.2).
- Repository DOI: **not yet minted**. This folder is prepared for deposit (e.g., Zenodo); after deposit, cite the repository name, version, DOI and URL in the manuscript Data Availability statement.
