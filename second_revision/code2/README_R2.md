# Second revision (Reviewer #4): code and results

This folder extends the first-revision code (`revision/` in the repository) with the
experiments requested in the second review round. Every script reuses the first-revision
pipeline (`pipeline.py`, `data.py`), folds and seeds; package versions are identical
(Python 3.13.18, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10,
NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1; AutoGluon 1.6.3 and TabPFN 0.1.11 with
PyTorch 2.13.0 under Python 3.12).

| Comment | Script | Output (`results2/`) | What it does |
|---|---|---|---|
| 1, 3 | `run_clean_hpo.py --suite core` | `cleanhpo_core_*.pkl` | Tuned stacks with partition-wise selection on the core suite; also recomputes the first-revision (fold-wise) stacks on the same partitions and seeds |
| 3 | `run_clean_hpo.py --suite ext --n-outer 3` | `cleanhpo_ext_*.pkl` | Nested tuning (25% hold-out selection) of LR, SVM, RF, XGBoost, LightGBM, CatBoost and the stacks on the extended suite |
| 2 | `run_calib_clean.py` | `calib_{core,ext}_{TREES,HET6}_*.pkl` | Calibration study: calibrator fitted on scores from refitting the whole pipeline in 3 calibration partitions, applied to the same meta-learner as Stack; exact replica of CalibratedClassifierCV |
| 5 | `run_bench.py` with `CASE_TREE_ENC=onehot|native` | `enc{onehot,native}_{core,ext}_A_*.pkl` | Encoding sensitivity on the nine datasets with multi-level nominal features |
| 6 | `run_bench.py` with `CASE_SUBSEED=1..4` | `extdraw{1..4}_A_*.pkl` | Four further stratified 5,000-row draws of the five capped datasets |
| 6 | `run_lcurve.py --reps 3` | `lcurve_*.pkl` | Learning curves (250-8,000 training rows, 1,000 test rows, 3 repetitions) |
| 7 | `run_automl.py --tag _medium30/_medium60/_medium300/_best60` | `automl_AutoGluon_*` | AutoGluon budget sensitivity on the first five main folds, one CPU per fit |
| 7 | `run_timing.py`, `run_automl.py --tag _iso` | `timing_iso.pkl`, `automl_*_iso_*` | End-to-end time per fold with no other process running |
| 4, all | `analyze2.py`, `tables2.py`, `fig_lcurve.py` | `out2/numbers2.json`, `out2/tables/*.tex`, `out2/figs/*` | Every number, table and figure of the revision |

`stats2.py` holds the paired tests (Wilcoxon with zero/tie handling as stated in the
paper, bootstrap CIs, Holm within families, TOST). `rev2.py` holds the tuning helpers
(`tune`, `nested_oof`) and fold-level checkpointing; every fold is computed with fixed
seeds, so an interrupted run resumes with identical results.

Run order: `run_clean_hpo.py`, `run_calib_clean.py`, `run_bench.py` (encodings, draws),
`run_lcurve.py`, `run_automl.py`, `run_timing.py` (alone on the machine), then
`python3 analyze2.py c4 c1 c2 c3 c5 c6 c7` and `python3 tables2.py`.
Table 2 of the paper (categorical declarations) is written by hand: `tab_catdecl_static.tex`.
The other tables are generated; tables wider than the text are shrunk only as far as needed by the
`\fitwidetab` macro defined in the manuscript preamble.

Environment variables: `CASE_RAW` (data folder), `CASE_OUT2` (results folder),
`CASE_RES1` (first-revision results, needed by the core tuning and calibration scripts).

Part of the computation ran on Kaggle CPU notebooks (4 vCPUs) with the same pinned
versions (`kaggle/` holds the job lists and runner); the rest ran on the two-vCPU machine
described in the paper. Hardware affects only the timings, which were measured separately.
