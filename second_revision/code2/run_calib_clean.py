"""
run_calib_clean.py -- Reviewer 4, comment 2.

Within each outer training fold:
  Stack          multinomial LR meta-learner fitted on ALL out-of-fold (OOF)
                 meta-features M_tr (the same OOF matrix as CASE).
  Stack-avg3     average of the three uncalibrated meta-learners that
                 CalibratedClassifierCV(cv=3) fits, each on 2/3 of M_tr.
  CASE           R1 definition: CalibratedClassifierCV(LR, cv=3, sigmoid):
                 each of 3 LRs fitted on 2/3 of M_tr, its Platt calibrator on the
                 remaining 1/3; the 3 calibrated models are averaged.
                 (re-computed here; must equal the stored R1 predictions)
  Stack+Platt (clean), Stack+Iso (clean)
                 the SAME fitted meta-learner as 'Stack', recalibrated with a
                 one-vs-rest Platt / isotonic map whose training scores come from
                 refitting the WHOLE stacking pipeline (base-model OOF + base refit
                 + meta-learner) inside each of 3 calibration-training partitions
                 of the outer training fold and predicting the held-out partition.
                 The calibrator is fitted on all n_tr pooled out-of-partition scores.
Paired contrasts:
  Stack+Platt(clean) - Stack      pure calibration effect, same meta-learner
  CASE - Stack-avg3                calibration effect inside CalibratedClassifierCV
  Stack-avg3 - Stack               meta-learner training size / averaging effect
"""
import argparse
import os
import pickle
import time
import numpy as np
from sklearn.calibration import _SigmoidCalibration
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import data
from pipeline import TREES, HET6, SEED, fit_predict, oof_predict, stack_predict
from rev2 import run_locked, ckpt_load, ckpt_save, RES1, RES2


def meta_lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def decision(lr, M):
    d = lr.decision_function(M)
    return d.reshape(-1, 1) if d.ndim == 1 else d


def fit_cal(D, y, K, method):
    cols = [1] if K == 2 else list(range(K))
    cals = []
    for j, k in enumerate(cols):
        c = _SigmoidCalibration() if method == "sigmoid" else IsotonicRegression(out_of_bounds="clip")
        c.fit(D[:, j], (y == k).astype(float))
        cals.append(c)
    return cals


def apply_cal(cals, D, K):
    P = np.zeros((D.shape[0], K))
    if K == 2:
        P[:, 1] = cals[0].predict(D[:, 0])
        P[:, 0] = 1 - P[:, 1]
        return P
    for k in range(K):
        P[:, k] = cals[k].predict(D[:, k])
    s = P.sum(1, keepdims=True)
    return np.divide(P, s, out=np.full_like(P, 1.0 / K), where=s != 0)


def pipeline_scores(Xa, ya, Xb, cats, X, K, members):
    """Fit the whole stacking pipeline on (Xa, ya); return meta-learner decision
    values for Xb."""
    oof = {}
    for m in members:
        O, _ = oof_predict(m, Xa, ya, cats, X)
        if O.shape[1] < K:
            O = np.hstack([O, np.zeros((len(ya), K - O.shape[1]))])
        oof[m] = O
    full = {m: fit_predict(m, Xa, ya, Xb, cats, X, K=K)[0] for m in members}
    lr = meta_lr().fit(np.hstack([oof[m] for m in members]), ya)
    return decision(lr, np.hstack([full[m] for m in members]))


def run(name, suite, members, n_folds):
    X, y, cats, info = data.load(name)
    K = int(y.max()) + 1
    src = pickle.load(open(os.path.join(RES1, f"{suite}_A_{name}.pkl"), "rb"))
    res = ckpt_load() or dict(name=name, y=y, folds=[], P={}, check={}, members=members,
                              done=0, fold_time=[])
    for i, (rep, f, tr, te) in enumerate(src["folds"][:n_folds]):
        if i < res["done"]:
            continue
        t0 = time.perf_counter()
        Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y[tr]
        res["folds"].append((rep, f, tr, te))
        full = {m: src["P"][m][i] for m in members}
        if src.get("oof"):
            oof = {m: src["oof"][i][m] for m in members}
        else:
            oof = {m: oof_predict(m, Xtr, ytr, cats, X)[0] for m in members}
        Mtr = np.hstack([oof[m] for m in members])
        Mte = np.hstack([full[m] for m in members])
        add = lambda lab, P: res["P"].setdefault(lab, []).append(P)
        # (1) Stack: one meta-learner on all OOF rows
        lr = meta_lr().fit(Mtr, ytr)
        add("Stack", lr.predict_proba(Mte))
        D_te = decision(lr, Mte)
        # (2) replicate CalibratedClassifierCV(cv=3): StratifiedKFold(3) without shuffling
        un, ca = [], []
        for a, b in StratifiedKFold(3).split(Mtr, ytr):
            lr_j = meta_lr().fit(Mtr[a], ytr[a])
            un.append(lr_j.predict_proba(Mte))
            cals = fit_cal(decision(lr_j, Mtr[b]), ytr[b], K, "sigmoid")
            ca.append(apply_cal(cals, decision(lr_j, Mte), K))
        add("Stack-avg3", np.mean(un, 0))
        add("CASE", np.mean(ca, 0))
        P_ccv, _ = stack_predict(Mtr, ytr, Mte, calib="sigmoid")
        res["check"].setdefault("max_abs_diff_vs_CCV", []).append(float(np.abs(P_ccv - np.mean(ca, 0)).max()))
        name_r1 = "CASE" if members == TREES else "CASE-H6"
        if name_r1 in src["P"]:
            res["check"].setdefault("max_abs_diff_vs_R1", []).append(
                float(np.abs(src["P"][name_r1][i] - np.mean(ca, 0)).max()))
        # (3) clean calibration scores: refit the whole pipeline per partition
        D_cal = np.zeros((len(ytr), D_te.shape[1]))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=SEED + 200).split(Xtr, ytr):
            D_cal[b] = pipeline_scores(Xtr.iloc[a], ytr[a], Xtr.iloc[b], cats, X, K, members)
        for meth, lab in (("sigmoid", "Stack+Platt (clean)"), ("isotonic", "Stack+Iso (clean)")):
            add(lab, apply_cal(fit_cal(D_cal, ytr, K, meth), D_te, K))
        # (4) reference: Platt fitted on the meta-learner's in-sample scores of its own training rows
        add("Stack+Platt (in-sample)", apply_cal(fit_cal(decision(lr, Mtr), ytr, K, "sigmoid"), D_te, K))
        res["done"] = i + 1
        res["fold_time"].append(time.perf_counter() - t0)
        ckpt_save(res)
        print(f"  calib {suite} {name:<22} fold{i} [{time.perf_counter()-t0:6.1f}s]", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["core", "ext"], required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--folds", type=int, default=25)
    ap.add_argument("--members", default="TREES", choices=["TREES", "HET6"])
    a = ap.parse_args()
    members = TREES if a.members == "TREES" else HET6
    os.makedirs(RES2, exist_ok=True)
    for d in a.datasets:
        fn = os.path.join(RES2, f"calib_{a.suite}_{a.members}_{d}.pkl")
        ok = run_locked(fn, lambda: run(d, a.suite, members, a.folds))
        print(("DONE " if ok else "skip ") + d, flush=True)
