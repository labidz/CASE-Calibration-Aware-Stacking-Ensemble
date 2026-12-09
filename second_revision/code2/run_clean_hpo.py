"""
run_clean_hpo.py -- Reviewer 4, comments 1 and 3.

Nested tuning in which base-model selection is repeated inside every stacking
training partition, so that no training row influences the configuration of
the base model that produces its own out-of-fold meta-feature.

  outer fold (validation never used)          -> final evaluation
    outer training fold
      final base models: tuned on the whole outer training fold, refit on it,
                         applied to the validation fold   (meta-features M_vl)
      stacking partition k = 1..3 (StratifiedKFold, seed 142):
          tune on the partition's training part (2/3), refit there,
          predict the held-out third                    (meta-features M_tr)
      meta-learner (+ Platt via CalibratedClassifierCV) fitted on M_tr

Core suite:   selection by 3-fold CV log-loss; the final tuned base models and
              their validation predictions are re-used from run_hpo.py (R1),
              so the only change is how M_tr is produced.  The R1 tuned stacks
              (configuration selected on the whole training fold) are recomputed
              alongside on the same partitions.
Extended:     selection by a single stratified 25 % hold-out (compute budget);
              everything is computed here; outer folds = the first N folds of
              repeat 1 of the main extended-suite CV (paired with fixed configs).
"""
import argparse
import os
import pickle
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold

import data
from pipeline import TREES, HET6, SEED, fit_predict
from rev2 import tune, nested_oof, fixed_oof, stacks, run_locked, ckpt_load, ckpt_save, RES1, RES2

LABELS = {"CASE": (TREES, "sigmoid"), "Stack": (TREES, None),
          "CASE-H6": (HET6, "sigmoid"), "Stack-H6": (HET6, None)}


def core(name):
    H = pickle.load(open(os.path.join(RES1, f"hpo_A_{name}.pkl"), "rb"))
    X, y, cats, info = data.load(name)
    K = int(y.max()) + 1
    res = ckpt_load() or dict(name=name, y=y, folds=H["folds"], P={}, sel={}, final_idx={},
                              done=0, fold_time=[])
    for f, (_, _, tr, te) in enumerate(H["folds"]):
        if f < res["done"]:
            continue
        t0 = time.perf_counter()
        Xtr, ytr = X.iloc[tr], y[tr]
        full = {m: H["P"][m][f] for m in HET6}
        clean, leaky = {}, {}
        for m in HET6:
            # model seed 142 for the OOF fits in both protocols, as in R1 (run_hpo.py),
            # so the two protocols differ only in where the configuration was selected
            clean[m], sel = nested_oof(m, Xtr, ytr, cats, X, K, "cv3", fit_seed=SEED + 100)
            leaky[m] = fixed_oof(m, Xtr, ytr, cats, X, K, H["best"][m][f], fit_seed=SEED + 100)
            res["sel"].setdefault(m, []).append(sel)
            res["final_idx"].setdefault(m, []).append(H["best_idx"][m][f])
        for lab, P in stacks(clean, full, ytr, LABELS).items():
            res["P"].setdefault(lab, []).append(P)
        for lab, P in stacks(leaky, full, ytr, LABELS).items():
            res["P"].setdefault(lab + " (R1)", []).append(P)
        for m in HET6:
            res["P"].setdefault(m, []).append(full[m])
        res["done"] = f + 1
        res["fold_time"].append(time.perf_counter() - t0)
        ckpt_save(res)
        print(f"  clean-HPO core {name:<12} fold{f} [{time.perf_counter()-t0:6.1f}s]", flush=True)
    return res


def ext(name, n_outer, models):
    X, y, cats, info = data.load(name)
    K = int(y.max()) + 1
    res = ckpt_load() or dict(name=name, y=y, folds=[], P={}, sel={}, final_idx={}, models=models,
                              selection="holdout25", done=0, fold_time=[])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for f, (tr, te) in enumerate(skf.split(X, y)):
        if f >= n_outer:
            break
        if f < res["done"]:
            continue
        t0 = time.perf_counter()
        Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y[tr]
        res["folds"].append((0, f, tr, te))
        full, oof = {}, {}
        for m in models:
            params, idx, _ = tune(m, Xtr, ytr, cats, X, K, "holdout")
            full[m], _, _ = fit_predict(m, Xtr, ytr, Xte, cats, X, params=params, K=K)
            res["final_idx"].setdefault(m, []).append(idx)
            res["P"].setdefault(m, []).append(full[m])
            oof[m], sel = nested_oof(m, Xtr, ytr, cats, X, K, "holdout")
            res["sel"].setdefault(m, []).append(sel)
            print(f"    {name} fold{f} {m} done [{time.perf_counter()-t0:6.1f}s]", flush=True)
        labs = {k: v for k, v in LABELS.items() if all(m in models for m in v[0])}
        for lab, P in stacks(oof, full, ytr, labs).items():
            res["P"].setdefault(lab, []).append(P)
        if all(m in models for m in TREES):
            res["P"].setdefault("SoftVote", []).append(np.mean([full[m] for m in TREES], 0))
        res["done"] = f + 1
        res["fold_time"].append(time.perf_counter() - t0)
        ckpt_save(res)
        print(f"  clean-HPO ext {name:<22} fold{f} [{time.perf_counter()-t0:6.1f}s]", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["core", "ext"], required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--n-outer", type=int, default=3)
    ap.add_argument("--models", nargs="+", default=HET6)
    a = ap.parse_args()
    os.makedirs(RES2, exist_ok=True)
    for d in a.datasets:
        fn = os.path.join(RES2, f"cleanhpo_{a.suite}_{d}.pkl")
        if a.suite == "core":
            ok = run_locked(fn, lambda: core(d))
        else:
            ok = run_locked(fn, lambda: ext(d, a.n_outer, a.models))
        print(("DONE " if ok else "skip ") + d, flush=True)
