#!/bin/bash
# Lane B (one CPU): extended-suite nested tuning -> clean calibration (extended) -> extras
cd /home/claude/work/code2
export PYTHONPATH=/home/claude/work/code2 CASE_RAW=/home/claude/data_raw OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=/home/claude/work/logs2
EXT="contraceptive_method yeast car_evaluation wine_quality_red mfeat_fourier segmentation hypothyroid kr_vs_kp splice spambase churn phoneme page_blocks satimage magic adult"
python3 run_clean_hpo.py --suite ext --n-outer 3 --datasets $EXT >> $L/B1_cleanhpo_ext.log 2>&1
python3 run_calib_clean.py --suite ext --members TREES --folds 5 --datasets $EXT >> $L/B2_calib_ext.log 2>&1
bash laneB_extra.sh
echo LANE_B_DONE
