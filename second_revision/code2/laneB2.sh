#!/bin/bash
# Lane B (container): clean calibration on the extended suite, then share the core HET6 calibration with lane A
cd /home/claude/work/code2
export PYTHONPATH=/home/claude/work/code2 CASE_RAW=/home/claude/data_raw OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=/home/claude/work/logs2
EXT="contraceptive_method yeast car_evaluation wine_quality_red mfeat_fourier segmentation hypothyroid kr_vs_kp splice spambase churn phoneme page_blocks satimage magic adult"
CORE="Haberman Heart Horse Glass Ecoli Ionosphere Pima German WDBC Sonar"
python3 run_calib_clean.py --suite ext --members TREES --folds 5 --datasets $EXT >> $L/B2_calib_ext.log 2>&1
python3 run_calib_clean.py --suite core --members HET6 --folds 25 --datasets $CORE >> $L/A3_calib_core_h6.log 2>&1
python3 run_calib_clean.py --suite core --members TREES --folds 25 --datasets $CORE >> $L/A2_calib_core.log 2>&1
echo LANE_B2_DONE
