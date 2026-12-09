#!/bin/bash
# Usage: setup_env.sh main|ag   -- creates /tmp/v1 (Python 3.13, round-1 pins) or /tmp/vag (Python 3.12, AutoGluon lock)
set -e
B=$(cd "$(dirname "$0")" && pwd)
pip install -q uv
if [ "$1" = "main" ]; then
  uv venv -q -p 3.13 /tmp/v1 && uv pip install -q -p /tmp/v1 -r $B/req_main.txt
  /tmp/v1/bin/python -c "import sklearn,xgboost,lightgbm,catboost,numpy,sys;print(sys.version.split()[0],sklearn.__version__,xgboost.__version__,lightgbm.__version__,catboost.__version__,numpy.__version__)"
else
  uv venv -q -p 3.12 /tmp/vag && uv pip install -q -p /tmp/vag -r $B/ag_lock.txt
  /tmp/vag/bin/python -c "import autogluon.tabular,tabpfn,torch,sys;print(sys.version.split()[0],autogluon.tabular.__version__,torch.__version__)"
fi
