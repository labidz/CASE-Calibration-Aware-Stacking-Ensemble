#!/bin/bash
# Usage: kaggle_jobs.sh JOBFILE NPROC  -- runs one command per line, NPROC at a time
B=$(cd "$(dirname "$0")" && pwd)
W=/kaggle/working
mkdir -p $W/results2 $W/logs
cd $B/code2
export PYTHONPATH=$B/code2 CASE_RAW=$B/data_raw CASE_OUT2=$W/results2 CASE_OUT=$W/results2 \
       OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PY=/tmp/v1/bin/python PYAG=/tmp/vag/bin/python L=$W/logs
grep -v '^#' $B/$1 | grep -v '^$' | xargs -P $2 -I{} bash -c '{}'
echo "ALL JOBS FINISHED $(date)"
