"""
rev2.py -- shared helpers for the second-round revision experiments.

Tuning:  10 candidate configurations per model (candidate 0 = the fixed
configuration of Table A1, candidates 1-9 = seeded random samples from the
spaces of Table A2; identical candidate list in every fold and partition).
Selection metric: mean log-loss, either 3-fold stratified CV (core suite) or a
single stratified 25 % hold-out (extended suite).
"""
import os
import pickle
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import log_loss

from pipeline import fit_predict, stack_predict, SEED
from run_hpo import candidates

RES2 = os.environ.get("CASE_OUT2", "/home/claude/work/results2")
RES1 = os.environ.get("CASE_RES1", "/home/claude/work/results")


def tune(model, Xtr, ytr, cats, X, K, selection="cv3", seed=SEED):
    """Return (best params, index of the best candidate, scores) selected on
    (Xtr, ytr) only."""
    cands = candidates(model)
    if selection == "cv3":
        splits = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr))
    else:  # single stratified hold-out of 25 %
        a, b = train_test_split(np.arange(len(ytr)), test_size=0.25, stratify=ytr,
                                random_state=seed)
        splits = [(a, b)]
    scores = []
    for params in cands:
        ll = []
        for a, b in splits:
            P, _, _ = fit_predict(model, Xtr.iloc[a], ytr[a], Xtr.iloc[b], cats, X,
                                  params=params, K=K)
            ll.append(log_loss(ytr[b], np.clip(P, 1e-15, 1), labels=np.arange(K)))
        scores.append(float(np.mean(ll)))
    i = int(np.argmin(scores))
    return cands[i], i, scores


def nested_oof(model, Xtr, ytr, cats, X, K, selection, part_seed=SEED + 100, fit_seed=SEED):
    """Out-of-fold probabilities in which the hyper-parameters used to predict
    each stacking partition were selected on that partition's training part
    only (no row influences the configuration that predicts it)."""
    O = np.zeros((len(ytr), K))
    sel = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=part_seed).split(Xtr, ytr):
        params, idx, _ = tune(model, Xtr.iloc[a], ytr[a], cats, X, K, selection)
        P, _, _ = fit_predict(model, Xtr.iloc[a], ytr[a], Xtr.iloc[b], cats, X,
                              params=params, K=K, seed=fit_seed)
        O[b] = P
        sel.append(idx)
    return O, sel


def fixed_oof(model, Xtr, ytr, cats, X, K, params, part_seed=SEED + 100, fit_seed=SEED):
    """OOF probabilities with a given configuration (used for the R1 tuned
    stacks, whose configuration was selected on the whole training fold)."""
    O = np.zeros((len(ytr), K))
    for a, b in StratifiedKFold(3, shuffle=True, random_state=part_seed).split(Xtr, ytr):
        P, _, _ = fit_predict(model, Xtr.iloc[a], ytr[a], Xtr.iloc[b], cats, X,
                              params=params, K=K, seed=fit_seed)
        O[b] = P
    return O


def stacks(oof, full, ytr, members_by_label):
    out = {}
    for label, (members, calib) in members_by_label.items():
        Mtr = np.hstack([oof[m] for m in members])
        Mte = np.hstack([full[m] for m in members])
        out[label], _ = stack_predict(Mtr, ytr, Mte, calib=calib)
    return out


CURRENT = {"fn": None}


def ckpt_load():
    """Partial results of an interrupted run of the current output file (or None).
    Every fold/step is computed with fixed seeds, so resuming gives the same numbers."""
    p = CURRENT["fn"] + ".partial"
    return pickle.load(open(p, "rb")) if CURRENT["fn"] and os.path.exists(p) else None


def ckpt_save(res):
    p = CURRENT["fn"] + ".partial"
    pickle.dump(res, open(p + ".tmp", "wb"))
    os.replace(p + ".tmp", p)


def run_locked(fn, worker):
    """Run worker() unless fn exists or another process holds fn.lock."""
    lock = fn + ".lock"
    if os.path.exists(fn) or os.path.exists(lock):
        return False
    open(lock, "w").close()
    CURRENT["fn"] = fn
    t0 = time.perf_counter()
    r = worker()
    r["wall_last_segment"] = time.perf_counter() - t0
    r["wall"] = float(sum(r.get("fold_time", []))) or r["wall_last_segment"]
    pickle.dump(r, open(fn + ".tmp", "wb"))
    os.replace(fn + ".tmp", fn)
    if os.path.exists(fn + ".partial"):
        os.remove(fn + ".partial")
    os.remove(lock)
    CURRENT["fn"] = None
    return True
