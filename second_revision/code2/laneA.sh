#!/bin/bash
# Lane A (one CPU): core-suite clean nested tuning -> clean calibration (core) -> extras
cd /home/claude/work/code2
export PYTHONPATH=/home/claude/work/code2 CASE_RAW=/home/claude/data_raw OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=/home/claude/work/logs2
CORE="Haberman Heart Horse Glass Ecoli Ionosphere Pima German WDBC Sonar"
python3 run_clean_hpo.py --suite core --datasets $CORE >> $L/A1_cleanhpo_core.log 2>&1
python3 run_calib_clean.py --suite core --members TREES --folds 25 --datasets $CORE >> $L/A2_calib_core.log 2>&1
python3 run_calib_clean.py --suite core --members HET6 --folds 25 --datasets $CORE >> $L/A3_calib_core_h6.log 2>&1
bash laneA_extra.sh
echo LANE_A_DONE
