"""
run_lcurve.py -- Reviewer 4, comment 6 (within-dataset sample-size analysis).

For each large extended-suite dataset, at full size (no 5,000 cap):
  repeat r = 0..R-1:
    hold out a stratified test set of 1,000 instances (seed 100 + r);
    from the remaining pool draw stratified training sets of size
    n in {250, 500, 1000, 2000, 4000, 8000} (only sizes <= pool; seed r);
    fit LR, SVM, RF, XGBoost, LightGBM, CatBoost (fixed configurations) and
    the stacks CASE, Stack and CASE-H6 on each training set; score on the test set.
The test set is identical for all n within a repeat, so differences across n
within a dataset reflect training-set size only.
"""
import argparse
import os
import pickle
import time
import numpy as np
from sklearn.model_selection import train_test_split

os.environ.setdefault("CASE_MAX_N", str(10 ** 9))
import data
from pipeline import TREES, HET6, fit_predict, oof_predict, stack_predict
from rev2 import run_locked, ckpt_load, ckpt_save, RES2

SIZES = [250, 500, 1000, 2000, 4000, 8000]
MODELS = ["LR", "SVM", "RF", "XGBoost", "LightGBM", "CatBoost"]


def run(name, reps):
    X, y, cats, info = data.load(name)
    K = int(y.max()) + 1
    res = ckpt_load() or dict(name=name, n_full=len(y), rows=[], fold_time=[])
    done = {(row["rep"], row["n"]) for row in res["rows"]}
    for r in range(reps):
        pool, test = train_test_split(np.arange(len(y)), test_size=1000, stratify=y,
                                      random_state=100 + r)
        for n in SIZES:
            if n > len(pool):
                continue
            try:
                tr, _ = train_test_split(pool, train_size=n, stratify=y[pool], random_state=r)
            except ValueError:
                continue
            if (r, n) in done:
                continue
            if np.bincount(y[tr], minlength=K).min() < 3:  # a class too rare for 3-fold OOF at this size
                print(f"  lcurve {name} rep{r} n={n} skipped: a class has fewer than 3 training rows", flush=True)
                continue
            t0 = time.perf_counter()
            Xtr, ytr, Xte, yte = X.iloc[tr], y[tr], X.iloc[test], y[test]
            full, oof = {}, {}
            for m in MODELS:
                full[m], _, _ = fit_predict(m, Xtr, ytr, Xte, cats, X, K=K)
                O, _ = oof_predict(m, Xtr, ytr, cats, X)
                if O.shape[1] < K:
                    O = np.hstack([O, np.zeros((len(ytr), K - O.shape[1]))])
                oof[m] = O
            preds = dict(full)
            for lab, members, cal in (("CASE", TREES, "sigmoid"), ("Stack", TREES, None),
                                      ("CASE-H6", HET6, "sigmoid")):
                preds[lab], _ = stack_predict(np.hstack([oof[m] for m in members]), ytr,
                                              np.hstack([full[m] for m in members]), calib=cal)
            res["rows"].append(dict(rep=r, n=n, y_test=yte, P=preds))
            res["fold_time"].append(time.perf_counter() - t0)
            ckpt_save(res)
            print(f"  lcurve {name:<14} rep{r} n={n:<5} [{time.perf_counter()-t0:6.1f}s]", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(RES2, exist_ok=True)
    for d in a.datasets:
        fn = os.path.join(RES2, f"lcurve_{d}.pkl")
        ok = run_locked(fn, lambda: run(d, a.reps))
        print(("DONE " if ok else "skip ") + d, flush=True)
