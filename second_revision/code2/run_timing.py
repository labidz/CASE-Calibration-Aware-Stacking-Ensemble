"""
run_timing.py -- Reviewer 4, comment 7: end-to-end wall-clock time per outer
fold measured in isolation (no other experiment running on the machine).

Timed: preprocessing + all model fits (incl. inner OOF fits for stacks) +
prediction of the validation fold. Same 10 outer folds (5x2, seeds 42-43) as the
AutoGluon/TabPFN comparison. Models single-threaded, as in all experiments.
"""
import argparse
import os
import pickle
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold

import data
from pipeline import TREES, HET6, SEED, fit_predict, oof_predict, stack_predict
from rev2 import RES2


def stack_time(members, Xtr, ytr, Xte, cats, X, K):
    t0 = time.perf_counter()
    oof, full = {}, {}
    for m in members:
        oof[m], _ = oof_predict(m, Xtr, ytr, cats, X)
        full[m], _, _ = fit_predict(m, Xtr, ytr, Xte, cats, X, K=K)
    P, _ = stack_predict(np.hstack([oof[m] for m in members]), ytr,
                         np.hstack([full[m] for m in members]), calib="sigmoid")
    return time.perf_counter() - t0, P


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    a = ap.parse_args()
    out = {}
    for d in a.datasets:
        X, y, cats, info = data.load(d)
        K = int(y.max()) + 1
        rows = []
        for rep in range(2):
            skf = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
            for f, (tr, te) in enumerate(skf.split(X, y)):
                Xtr, ytr, Xte = X.iloc[tr], y[tr], X.iloc[te]
                t0 = time.perf_counter()
                Pc, _, _ = fit_predict("CatBoost", Xtr, ytr, Xte, cats, X, K=K)
                t_cat = time.perf_counter() - t0
                t_case, Pcase = stack_time(TREES, Xtr, ytr, Xte, cats, X, K)
                t_h6, _ = stack_time(HET6, Xtr, ytr, Xte, cats, X, K)
                rows.append({"rep": rep, "fold": f, "CatBoost": t_cat, "CASE": t_case,
                             "CASE-H6": t_h6, "acc_case": float((Pcase.argmax(1) == y[te]).mean())})
                print(f"  timing {d:<12} rep{rep} fold{f} CatBoost {t_cat:.2f}s CASE {t_case:.2f}s "
                      f"CASE-H6 {t_h6:.2f}s", flush=True)
        out[d] = rows
    os.makedirs(RES2, exist_ok=True)
    pickle.dump(out, open(os.path.join(RES2, "timing_iso.pkl"), "wb"))
    print("DONE timing")
