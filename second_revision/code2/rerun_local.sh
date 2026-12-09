#!/bin/bash
# Local reruns of the two Kaggle jobs that failed (data unpacking; rare class at n=250)
cd /home/claude/work/code2
export PYTHONPATH=/home/claude/work/code2 CASE_RAW=/home/claude/data_raw CASE_OUT=/home/claude/work/results2 CASE_OUT2=/home/claude/work/results2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=/home/claude/work/logs2
python3 run_lcurve.py --reps 3 --datasets page_blocks >> $L/LC_page_blocks_local.log 2>&1 &
for e in onehot native; do CASE_MODELS="LR SVM RF XGBoost LightGBM CatBoost" CASE_TREE_ENC=$e python3 run_bench.py --datasets contraceptive_method --protocol A --repeats 2 --tag enc${e}_ext >> $L/ENC_${e}_cmc_local.log 2>&1; done
wait
echo RERUN_DONE
