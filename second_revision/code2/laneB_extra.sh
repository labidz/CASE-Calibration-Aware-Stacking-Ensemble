#!/bin/bash
# Lane B extras: AutoGluon medium_quality 300 s (one CPU)
cd /home/claude/work/code2
export PYTHONPATH=/home/claude/work/code2 CASE_RAW=/home/claude/data_raw OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=/home/claude/work/logs2
CORE="Haberman Heart Horse Sonar Glass Ecoli Ionosphere WDBC Pima German"
/home/claude/venv_ag/bin/python run_automl.py --method AutoGluon --time-limit 300 --num-cpus 1 --folds 5 --tag _medium300 --datasets $CORE >> $L/B4_ag_medium300.log 2>&1
echo LANE_B_EXTRA_DONE
