#!/bin/bash
# Isolated end-to-end timing (run only when nothing else is running on the machine)
cd /home/claude/work/code2
export PYTHONPATH=/home/claude/work/code2 CASE_RAW=/home/claude/data_raw CASE_OUT2=/home/claude/work/results2
L=/home/claude/work/logs2
CORE="Haberman Heart Horse Sonar Glass Ecoli Ionosphere WDBC Pima German"
lscpu > $L/C0_lscpu.txt; nproc >> $L/C0_lscpu.txt
OMP_NUM_THREADS=1 python3 run_timing.py --datasets $CORE >> $L/C1_timing.log 2>&1
/home/claude/venv_ag/bin/python run_automl.py --method TabPFN --folds 10 --tag _iso --datasets $CORE >> $L/C2_tabpfn_iso.log 2>&1
/home/claude/venv_ag/bin/python run_automl.py --method AutoGluon --time-limit 30 --folds 10 --tag _iso --datasets $CORE >> $L/C3_ag_iso.log 2>&1
echo ISOLATED_DONE
