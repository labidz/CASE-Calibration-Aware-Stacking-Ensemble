#!/bin/bash
# Usage: kaggle_jobs3.sh JOBFILE NPROC (bundle in /tmp/b); one command per line, NPROC at a time
B=/tmp/b
W=/kaggle/working
mkdir -p $W/results2 $W/logs
cd $B/code2
export PYTHONPATH=$B/code2 CASE_RAW=$B/data_raw CASE_OUT2=$W/results2 CASE_OUT=$W/results2 \
       OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PY=/tmp/v1/bin/python L=$W/logs
grep -v '^#' "$1" | grep -v '^$' | xargs -d '\n' -P $2 -I{} bash -c '{}'
echo "ALL JOBS FINISHED $(date)"
