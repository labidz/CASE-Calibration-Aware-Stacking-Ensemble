"""
analyze2.py -- tables, figures and numbers for the second-round revision
(Reviewer 4). Every number quoted in the revised manuscript and the response
letter is read from out2/numbers2.json, which this script writes.
"""
import glob
import re
import json
import os
import pickle
import numpy as np
import pandas as pd

import data
import metrics as M
import stats2 as S2

RES1 = "/home/claude/work/results"
RES2 = "/home/claude/work/results2"
OUT = "/home/claude/work/out2"
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figs")
for d in (TAB, FIG):
    os.makedirs(d, exist_ok=True)

MAIN = ["LR", "SVM", "kNN", "RF", "XGBoost", "LightGBM", "CatBoost", "MLP", "CASE"]
BASEL = MAIN[:-1]
ABL9 = ["Stack", "CASE-Iso", "SoftVote", "CatBoost", "CatBoost+Platt", "CatBoost+Iso",
        "SelectBest", "CASE-H4", "CASE-H6"]
SHORT = {"Heart": "Heart", "WDBC": "WDBC", "Haberman": "Haberman", "Horse": "Horse Colic",
         "Pima": "Pima", "Ecoli": "E.coli", "Sonar": "Sonar", "German": "German",
         "Glass": "Glass", "Ionosphere": "Ionosphere"}
for k, v in data.EXT_META.items():
    SHORT[k] = v["short"]
LOWER = {"ll", "brier", "ece"}
NUM = {}


def load(pattern, root=RES1):
    out = {}
    for fn in sorted(glob.glob(os.path.join(root, pattern))):
        r = pickle.load(open(fn, "rb"))
        out[r["name"]] = r
    return out


def fold_scores(res, model, keys=("acc", "ll", "brier", "ece", "bacc", "f1"), folds=None):
    fm = M.all_fold_metrics(res, model)          # memoised per (result, model)
    out = {k: [] for k in keys}
    for i, m in enumerate(fm):
        if folds is not None and i not in folds:
            continue
        for k in keys:
            out[k].append(m[k])
    return out


def ds_means(R, order, models, key, folds=None):
    df = pd.DataFrame(index=order, columns=models, dtype=float)
    for d in order:
        for m in models:
            df.loc[d, m] = np.mean(fold_scores(R[d], m, (key,), folds)[key])
    return df


def tables2_minus(text):
    """Typeset a negative number written in text mode (-0.0012) with a proper minus sign;
    math ($...$) is left alone."""
    parts = re.split(r"(\$[^$]*\$)", text)
    return "".join(x if k % 2 else re.sub(r"(?<![\w\\-])-(?=\d)", r"$-$", x) for k, x in enumerate(parts))


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def sgn(x, nd=4):
    return f"{x:+.{nd}f}"


def ci_fmt(ci, nd=4):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def contrast_rows(dfA, ref, others, key, fam_id, desc_prefix=""):
    rows = []
    for o in others:
        r = S2.paired(dfA[ref].values, dfA[o].values, lower_better=key in LOWER)
        r.update(A=ref, B=o, metric=key, family=fam_id)
        rows.append(r)
    return S2.family(rows)


# ------------------------------------------------------------------ C4
def c4_contrasts():
    RA = load("core_A_*.pkl")
    E = load("ext_A_*.pkl")
    core = [d for d in data.CORE_ORDER if d in RA]
    ext = [d for d in data.EXT_ORDER if d in E]
    fams = []
    for key in ("acc", "ece", "ll"):
        dc = ds_means(RA, core, ["CASE"] + ABL9, key)
        de = ds_means(E, ext, ["CASE"] + ABL9, key)
        dp = pd.concat([dc, de])
        for suite, df in (("core", dc), ("ext", de), ("pooled", dp)):
            fid = f"F2-{suite}-{key}"
            # ablation family: every variant against CASE (A = variant, B = CASE)
            rows = []
            for v in ABL9:
                r = S2.paired(df[v].values, df["CASE"].values, lower_better=key in LOWER)
                r.update(A=v, B="CASE", metric=key, family=fid, suite=suite)
                rows.append(r)
            fams.append(S2.family(rows))
    # primary pre-specified family on accuracy (CASE vs 8 baselines)
    for key in ("acc", "bacc", "f1"):
        dc = ds_means(RA, core, MAIN, key)
        de = ds_means(E, ext, MAIN, key)
        for suite, df in (("core", dc), ("ext", de), ("pooled", pd.concat([dc, de]))):
            rows = []
            for b in BASEL:
                r = S2.paired(df["CASE"].values, df[b].values)
                r.update(A="CASE", B=b, metric=key, family=f"F1-{suite}-{key}", suite=suite)
                rows.append(r)
            fams.append(S2.family(rows))
    # exploratory (post hoc) family: CASE-H6 against the other designs, pooled
    for key in ("acc", "ll"):
        dp = pd.concat([ds_means(RA, core, ["CASE-H6", "CASE", "Stack", "SoftVote",
                                            "CatBoost+Platt", "SelectBest"], key),
                        ds_means(E, ext, ["CASE-H6", "CASE", "Stack", "SoftVote",
                                          "CatBoost+Platt", "SelectBest"], key)])
        rows = []
        for b in ["CASE", "Stack", "SoftVote", "CatBoost+Platt", "SelectBest"]:
            r = S2.paired(dp["CASE-H6"].values, dp[b].values, lower_better=key in LOWER)
            r.update(A="CASE-H6", B=b, metric=key, family=f"F3-pooled-{key}", suite="pooled")
            rows.append(r)
        fams.append(S2.family(rows))
    flat = [r for f in fams for r in f]
    NUM["contrasts"] = flat
    return flat


def c4_table(flat):
    """LaTeX longtable with every contrast used in the text."""
    lab = {"acc": "accuracy", "ece": "ECE", "ll": "log-loss", "bacc": "balanced accuracy", "f1": "macro-F1"}
    suite_lab = {"core": "core suite", "ext": "extended suite", "extended": "extended suite", "pooled": "pooled suites"}
    fam_desc = {"F1": "pre-specified, primary", "F2": "ablation, pre-specified", "F3": "exploratory"}
    head = r"A & B & $N$ & $\Delta$ & 95\% CI & W/T/L & $W$ & $p$ & $p_{\text{Holm}}$ \\"
    L = [r"\begin{footnotesize}", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{longtable}{@{}llrrcrrll@{}}",
         r"\caption{Complete results of every paired contrast reported in the text. Rows are grouped by "
         r"family, suite and metric (group headings); $m$: number of contrasts in the family. "
         r"F1 = CASE against the eight baselines (pre-specified, primary); "
         r"F2 = each ablation variant against CASE (variants and contrasts specified before "
         r"the ablation results were seen); F3 = CASE-H6 against the other designs "
         r"(exploratory: chosen after the ablation results were seen). Holm's adjustment is "
         r"applied within each family, i.e.\ within one suite and one metric. "
         r"$N$: datasets (core: 10, extended: 16, pooled: 26; per-dataset scores are "
         r"means over the outer folds). $\Delta$: mean paired difference A $-$ B, signed so "
         r"that a positive value favours A (for ECE and log-loss, B $-$ A); CI: 95\% bootstrap "
         r"interval over datasets (10{,}000 resamples). W/T/L: datasets on which A is "
         r"better/tied ($|\Delta|<10^{-12}$)/worse; ties are discarded before the Wilcoxon "
         r"signed-rank test; equal $|\Delta|$ receive average ranks; $W$: the smaller of the two signed-rank sums. "
         r"$p$: SciPy~1.18 \texttt{method=" + '"auto"' + r"}, i.e.\ the exact null distribution when no $|\Delta|$ are "
         r"tied and $n\le50$, a permutation over all sign patterns with tied $|\Delta|$ and $n\le13$, otherwise "
         r"the normal approximation with tie correction (marked $^{\dagger}$); in this table every $p$ without "
         r"a mark is exact.}\label{tab:contrasts}\\",
         r"\toprule", head, r"\midrule", r"\endfirsthead",
         r"\multicolumn{9}{@{}l}{\textit{Table~\ref{tab:contrasts} (continued)}} \\",
         r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    last = None
    for r in flat:
        fid = r["family"]
        if fid != last:
            if last is not None:
                L.append(r"\midrule")
            f0, suite, key = fid.split("-")
            L.append(r"\multicolumn{9}{@{}l}{\textit{" + f"{f0} ({fam_desc[f0]}): {suite_lab.get(suite, suite)}, "
                     f"{lab[key]}; $m={r['family_size']}$" + r"}} \\")
            last = fid
        nd = 4 if r["metric"] in ("acc", "bacc", "f1", "ece") else 3
        dag = r"$^{\dagger}$" if r["method"].startswith("normal") else ""
        assert r["method"] == "exact" or dag, r["method"]
        L.append(f"{r['A']} & {r['B']} & {r['N']} & {sgn(r['mean'], nd)} & {ci_fmt(r['ci'], nd)} & "
                 f"{r['wins']}/{r['ties']}/{r['losses']} & {r['W']:.1f} & {pfmt(r['p'])}{dag} & {pfmt(r['p_holm'])} \\\\")
    L += [r"\end{longtable}", r"\end{footnotesize}"]
    open(os.path.join(TAB, "contrasts.tex"), "w").write(tables2_minus("\n".join(L)))


def c4_perdataset():
    """Per-dataset paired differences behind every F2/F3 contrast (CSV) and a LaTeX table for the
    exploratory CASE-H6 contrasts quoted in the text."""
    RA = load("core_A_*.pkl")
    E = load("ext_A_*.pkl")
    core = [d for d in data.CORE_ORDER if d in RA]
    ext = [d for d in data.EXT_ORDER if d in E]
    models = ["CASE", "CASE-H6"] + [m for m in ABL9 if m != "CASE-H6"]
    recs = []
    for key in ("acc", "ll", "brier", "ece"):
        dp = pd.concat([ds_means(RA, core, models, key), ds_means(E, ext, models, key)])
        for d in dp.index:
            for m in models:
                recs.append(dict(dataset=d, suite="core" if d in core else "extended", metric=key,
                                 model=m, score=float(dp.loc[d, m])))
    long = pd.DataFrame(recs)
    long.to_csv(os.path.join(OUT, "per_dataset_scores_ablation.csv"), index=False)
    w = long.pivot_table(index=["dataset", "suite"], columns=["metric", "model"], values="score")
    order = core + ext
    w = w.reindex(order, level=0)
    L = [r"\begin{table}[t]",
         r"\caption{Per-dataset paired differences behind the exploratory family F3 (Table~\ref{tab:contrasts}): "
         r"CASE-H6 against CatBoost+Platt and against SelectBest. Accuracy: CASE-H6 $-$ other (positive favours "
         r"CASE-H6); log-loss: other $-$ CASE-H6 (positive favours CASE-H6). Means over the outer folds of each "
         r"dataset (core: 25 folds; extended: 10 folds).}\label{tab:perdataset_h6}",
         r"\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep\fill}llrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{vs CatBoost+Platt} & \multicolumn{2}{c}{vs SelectBest} \\",
         r"\cmidrule{3-4}\cmidrule{5-6}",
         r"Dataset & Suite & $\Delta$Acc & $\Delta$LL & $\Delta$Acc & $\Delta$LL \\", r"\midrule"]
    out = {}
    for (d, suite), row in w.iterrows():
        v = []
        for b in ("CatBoost+Platt", "SelectBest"):
            da = row[("acc", "CASE-H6")] - row[("acc", b)]
            dl = row[("ll", b)] - row[("ll", "CASE-H6")]
            v += [da, dl]
        out[d] = v
        L.append(f"{SHORT.get(d, d)} & {suite} & " + " & ".join(f"{x:+.4f}" for x in v) + r" \\")
    L += [r"\midrule",
          "Mean & & " + " & ".join(f"{np.mean([out[d][j] for d in out]):+.4f}" for j in range(4)) + r" \\",
          "Positive / negative & & " + " & ".join(
              f"{sum(out[d][j] > 1e-12 for d in out)}/{sum(out[d][j] < -1e-12 for d in out)}" for j in range(4)) + r" \\",
          r"\botrule", r"\end{tabular*}", r"\end{table}"]
    open(os.path.join(TAB, "perdataset_h6.tex"), "w").write(tables2_minus("\n".join(L)))
    NUM["c4_perdataset_h6"] = out


# ------------------------------------------------------------------ C1
def c1_clean_core():
    C = load("cleanhpo_core_*.pkl", RES2)
    H = load("hpo_A_*.pkl")
    order = [d for d in data.CORE_ORDER if d in C]
    if not order:
        return
    out = dict(order=order)
    # sanity: recomputed R1 tuned stacks equal the stored R1 predictions
    chk = []
    for d in order:
        for f in range(len(C[d]["folds"])):
            chk.append(float(np.abs(C[d]["P"]["CASE (R1)"][f] - H[d]["P"]["CASE"][f]).max()))
            chk.append(float(np.abs(C[d]["P"]["CASE-H6 (R1)"][f] - H[d]["P"]["CASE-H6"][f]).max()))
    out["max_abs_diff_R1_recomputed"] = max(chk)
    rows = []
    for lab in ("CASE", "Stack", "CASE-H6", "Stack-H6"):
        for key in ("acc", "ll"):
            a = ds_means(C, order, [lab], key)[lab].values
            b = ds_means(C, order, [lab + " (R1)"], key)[lab + " (R1)"].values
            r = S2.paired(a, b, lower_better=key in LOWER)
            # fold-level differences (50 paired outer folds)
            fa = np.concatenate([fold_scores(C[d], lab, (key,))[key] for d in order])
            fb = np.concatenate([fold_scores(C[d], lab + " (R1)", (key,))[key] for d in order])
            fd = (fb - fa) if key in LOWER else (fa - fb)
            r.update(label=lab, metric=key, clean=float(a.mean()), r1=float(b.mean()),
                     fold_mean=float(fd.mean()), fold_ci=S2.boot_ci(fd).tolist(),
                     fold_w=int((fd > 1e-12).sum()), fold_t=int((np.abs(fd) <= 1e-12).sum()),
                     fold_l=int((fd < -1e-12).sum()), n_folds=len(fd))
            rows.append(r)
    out["clean_vs_r1"] = rows
    # tuned comparison with the clean stacks (replaces R1 Table 11 stacks)
    tuned = ["LR", "SVM", "kNN", "RF", "XGBoost", "LightGBM", "CatBoost", "MLP"]
    acc_t = ds_means(H, order, tuned, "acc")
    for lab in ("CASE", "CASE-H6"):
        acc_t[lab] = ds_means(C, order, [lab], "acc")[lab]
        acc_t[lab + " (R1)"] = ds_means(C, order, [lab + " (R1)"], "acc")[lab + " (R1)"]
    ll_t = ds_means(H, order, tuned, "ll")
    for lab in ("CASE", "CASE-H6"):
        ll_t[lab] = ds_means(C, order, [lab], "ll")[lab]
    from scipy.stats import friedmanchisquare, rankdata
    cols = tuned + ["CASE"]
    R = np.vstack([rankdata(-r) for r in acc_t[cols].values])
    out["tuned_avg_rank"] = dict(zip(cols, R.mean(0).tolist()))
    fr = friedmanchisquare(*acc_t[cols].values.T)
    out["tuned_friedman_p"] = float(fr.pvalue)
    Nd, kk = len(order), len(cols)
    chi2 = float(fr.statistic)
    FF = (Nd - 1) * chi2 / (Nd * (kk - 1) - chi2)
    from scipy.stats import f as fdist
    out["tuned_friedman_chi2"] = chi2
    out["tuned_iman_davenport"] = dict(F=FF, p=float(fdist.sf(FF, kk - 1, (kk - 1) * (Nd - 1))))
    # R1 Table 11 layout: fixed vs tuned per model on the same five outer folds
    RA = load("core_A_*.pkl")
    fixed = ds_means(RA, order, tuned + ["CASE", "CASE-H6"], "acc", list(range(5)))
    for d in order:  # pairing check: the tuning folds are folds 0-4 of the main protocol
        for i in range(5):
            assert np.array_equal(H[d]["folds"][i][3], RA[d]["folds"][i][3])
    tvf = {}
    for m in tuned + ["CASE", "CASE-H6"]:
        r = S2.paired(acc_t[m].values, fixed[m].values)
        sel0 = (float(np.mean([i == 0 for d in order for i in H[d]["best_idx"][m]]))
                if m in tuned else None)
        tvf[m] = dict(fixed=float(fixed[m].mean()), tuned=float(acc_t[m].mean()), d=r["mean"],
                      w=r["wins"], t=r["ties"], l=r["losses"], p=r["p"], fixed_selected=sel0)
    out["tuned_vs_fixed"] = tvf
    out["tuned_mean_acc"] = acc_t.mean().to_dict()
    out["tuned_mean_ll"] = ll_t.mean().to_dict()
    fam = []
    for b in tuned:
        r = S2.paired(acc_t["CASE"].values, acc_t[b].values)
        r.update(A="CASE (clean, tuned)", B=b + " (tuned)")
        fam.append(r)
    out["case_vs_tuned"] = S2.family(fam)
    fam = []
    for b in tuned:
        r = S2.paired(acc_t["CASE-H6"].values, acc_t[b].values)
        r.update(A="CASE-H6 (clean, tuned)", B=b + " (tuned)")
        fam.append(r)
    out["h6_vs_tuned"] = S2.family(fam)
    # how often the configuration chosen inside a partition equals the one chosen on the whole fold
    agree = {}
    for m in C[order[0]]["sel"]:
        tot = same = 0
        for d in order:
            for f, parts in enumerate(C[d]["sel"][m]):
                for idx in parts:
                    tot += 1
                    same += int(idx == C[d]["final_idx"][m][f])
        agree[m] = same / tot
    out["selection_agreement"] = agree
    out["per_dataset_acc"] = acc_t.to_dict()
    NUM["c1"] = out


# ------------------------------------------------------------------ C2
C2_LABELS = ["Stack", "Stack-avg3", "CASE", "Stack+Platt (clean)", "Stack+Iso (clean)",
             "Stack+Platt (in-sample)"]
C2_CONTRASTS = [("Stack+Platt (clean)", "Stack"), ("Stack+Iso (clean)", "Stack"),
                ("CASE", "Stack-avg3"), ("Stack-avg3", "Stack"), ("CASE", "Stack")]


def c2_calibration():
    out = {}
    for tag, pat in (("core", "calib_core_TREES_*.pkl"), ("core_h6", "calib_core_HET6_*.pkl"),
                     ("ext", "calib_ext_TREES_*.pkl")):
        R = load(pat, RES2)
        order = [d for d in data.CORE_ORDER + data.EXT_ORDER if d in R]
        if not order:
            continue
        o = dict(order=order, N=len(order))
        o["check_max_abs_diff_vs_R1"] = max(max(R[d]["check"].get("max_abs_diff_vs_R1", [0])) for d in order)
        o["check_max_abs_diff_vs_CCV"] = max(max(R[d]["check"]["max_abs_diff_vs_CCV"]) for d in order)
        means = {}
        for key in ("acc", "ll", "brier", "ece"):
            df = ds_means(R, order, C2_LABELS, key)
            means[key] = df.mean().to_dict()
            fam = []
            for a, b in C2_CONTRASTS:
                r = S2.paired(df[a].values, df[b].values, lower_better=key in LOWER)
                r.update(A=a, B=b, metric=key)
                # raw difference A - B (not sign-flipped), for reporting log-loss etc. directly
                r["raw_mean"] = float((df[a] - df[b]).mean())
                r["raw_ci"] = S2.boot_ci((df[a] - df[b]).values).tolist()
                fam.append(r)
            o[key] = S2.family(fam)
        o["means"] = means
        out[tag] = o
    NUM["c2"] = out


# ------------------------------------------------------------------ C3
def c3_ext_tuned():
    T = load("cleanhpo_ext_*.pkl", RES2)
    E = load("ext_A_*.pkl")
    order = [d for d in data.EXT_ORDER if d in T]
    if not order:
        return
    nf = min(len(T[d]["folds"]) for d in order)
    folds = list(range(nf))
    for d in order:  # paired folds must coincide
        for i in folds:
            assert np.array_equal(T[d]["folds"][i][3], E[d]["folds"][i][3])
    out = dict(order=order, N=len(order), n_outer=nf)
    singles = ["LR", "SVM", "RF", "XGBoost", "LightGBM", "CatBoost"]
    stacks_ = ["CASE", "Stack", "SoftVote", "CASE-H6"]
    rows = []
    for key in ("acc", "ll"):
        dt = ds_means(T, order, singles + stacks_ + ["Stack-H6"], key, folds)
        df = ds_means(E, order, singles + stacks_, key, folds)
        out[f"tuned_mean_{key}"] = dt.mean().to_dict()
        out[f"fixed_mean_{key}"] = df.mean().to_dict()
        fam = []
        for m in singles + stacks_:
            r = S2.paired(dt[m].values, df[m].values, lower_better=key in LOWER)
            r.update(A=m + " (tuned)", B=m + " (fixed)", metric=key, model=m)
            fam.append(r)
        out[f"tuned_vs_fixed_{key}"] = S2.family(fam)
        for ref in ("CASE", "CASE-H6"):
            fam = []
            for b in singles:
                r = S2.paired(dt[ref].values, dt[b].values, lower_better=key in LOWER)
                r.update(A=ref + " (tuned)", B=b + " (tuned)", metric=key)
                fam.append(r)
            out[f"{ref}_vs_tuned_{key}"] = S2.family(fam)
        if key == "acc":
            from scipy.stats import rankdata, friedmanchisquare
            cols = singles + ["CASE"]
            R = np.vstack([rankdata(-r) for r in dt[cols].values])
            out["tuned_avg_rank"] = dict(zip(cols, R.mean(0).tolist()))
            out["tuned_friedman_p"] = float(friedmanchisquare(*dt[cols].values.T).pvalue)
            out["per_dataset_tuned_acc"] = dt.to_dict()
            out["per_dataset_fixed_acc"] = df.to_dict()
    # pooled tuned comparison: core (clean tuned stacks, 5 folds) + extended (3 folds)
    if "c1" in NUM:
        C = load("cleanhpo_core_*.pkl", RES2)
        H = load("hpo_A_*.pkl")
        core = NUM["c1"]["order"]
        for key in ("acc", "ll"):
            pc = ds_means(H, core, singles, key)
            for lab in ("CASE", "CASE-H6"):
                pc[lab] = ds_means(C, core, [lab], key)[lab]
            pe = ds_means(T, order, singles + ["CASE", "CASE-H6"], key, folds)
            pool = pd.concat([pc, pe])
            for ref in ("CASE", "CASE-H6"):
                fam = []
                for b in singles:
                    r = S2.paired(pool[ref].values, pool[b].values, lower_better=key in LOWER)
                    r.update(A=ref + " (tuned)", B=b + " (tuned)", metric=key)
                    fam.append(r)
                out[f"pooled_{ref}_vs_tuned_{key}"] = S2.family(fam)
            if key == "acc":
                from scipy.stats import rankdata, friedmanchisquare
                cols = singles + ["CASE"]
                R = np.vstack([rankdata(-r) for r in pool[cols].values])
                out["pooled_tuned_avg_rank"] = dict(zip(cols, R.mean(0).tolist()))
                out["pooled_tuned_friedman_p"] = float(friedmanchisquare(*pool[cols].values.T).pvalue)
                out["pooled_N"] = len(pool)
    agree = {}
    for m in T[order[0]]["sel"]:
        tot = same = 0
        for d in order:
            for f, parts in enumerate(T[d]["sel"][m]):
                for idx in parts:
                    tot += 1
                    same += int(idx == T[d]["final_idx"][m][f])
        agree[m] = same / tot
    out["selection_agreement"] = agree
    out["default_selected"] = {m: float(np.mean([i == 0 for d in order for i in T[d]["final_idx"][m]]))
                               for m in T[order[0]]["final_idx"]}
    NUM["c3"] = out


# ------------------------------------------------------------------ C5
ENC_CORE = ["Heart", "Horse", "German"]
ENC_EXT = ["contraceptive_method", "kr_vs_kp", "hypothyroid", "churn", "adult", "splice"]
ENC_MODELS = ["RF", "XGBoost", "LightGBM", "CatBoost", "SoftVote", "Stack", "CASE", "CASE-H6"]


def c5_encoding():
    RA = load("core_A_*.pkl")
    E = load("ext_A_*.pkl")
    base = {**{d: RA[d] for d in ENC_CORE}, **{d: E[d] for d in ENC_EXT}}
    out = {}
    alts = {}
    for enc in ("onehot", "native"):
        Rc = load(f"enc{enc}_core_A_*.pkl", RES2)
        Re = load(f"enc{enc}_ext_A_*.pkl", RES2)
        R = {**Rc, **Re}
        order = [d for d in ENC_CORE + ENC_EXT if d in R]
        if not order:
            continue
        alts[enc] = (R, order)
        # sanity: LR and SVM do not depend on the tree encoding
        same = max(float(np.abs(R[d]["P"][m][i] - base[d]["P"][m][i]).max())
                   for d in order for m in ("LR", "SVM") for i in range(len(R[d]["folds"])))
        o = dict(order=order, N=len(order), lr_svm_max_abs_diff=same)
        for key in ("acc", "ll"):
            da = ds_means(R, order, ENC_MODELS, key)
            db = ds_means(base, order, ENC_MODELS, key)
            o[f"per_dataset_{key}"] = da.to_dict()
            o[f"base_per_dataset_{key}"] = db.to_dict()
            fam = []
            for m in ENC_MODELS:
                r = S2.paired(da[m].values, db[m].values, lower_better=key in LOWER)
                r.update(A=f"{m} ({enc})", B=f"{m} (ordinal)", metric=key, model=m)
                fam.append(r)
            o[f"vs_ordinal_{key}"] = S2.family(fam)
            # the main comparisons within each encoding
            for ref in ("CASE", "CASE-H6"):
                fam = []
                for b in ["RF", "XGBoost", "LightGBM", "CatBoost"]:
                    r = S2.paired(da[ref].values, da[b].values, lower_better=key in LOWER)
                    r.update(A=ref, B=b, metric=key)
                    fam.append(r)
                o[f"{ref}_vs_trees_{key}"] = S2.family(fam)
        out[enc] = o
    # pooled main comparison (CASE vs the eight baselines, N = 26) with the tree-model
    # and stack results of the nine affected datasets replaced by each alternative encoding
    core = [d for d in data.CORE_ORDER if d in RA]
    ext = [d for d in data.EXT_ORDER if d in E]
    main_models = MAIN
    pooled_base = pd.concat([ds_means(RA, core, main_models, "acc"), ds_means(E, ext, main_models, "acc")])
    for enc, (R, order) in alts.items():
        pooled = pooled_base.copy()
        sub = ds_means(R, order, ["RF", "XGBoost", "LightGBM", "CatBoost", "CASE"], "acc")
        for d in order:
            for m in sub.columns:
                pooled.loc[d, m] = sub.loc[d, m]
        from scipy.stats import rankdata, friedmanchisquare
        Rk = np.vstack([rankdata(-r) for r in pooled[MAIN].values])
        fam = []
        for b in BASEL:
            r = S2.paired(pooled["CASE"].values, pooled[b].values)
            r.update(A="CASE", B=b)
            fam.append(r)
        out[enc]["pooled_main"] = dict(avg_rank=dict(zip(MAIN, Rk.mean(0).tolist())),
                                       friedman_p=float(friedmanchisquare(*pooled[MAIN].values.T).pvalue),
                                       wil=S2.family(fam), N=len(pooled))
    NUM["c5"] = out


# ------------------------------------------------------------------ C6
CAPPED = ["phoneme", "page_blocks", "satimage", "magic", "adult"]


def c6_draws_and_size():
    RA = load("core_A_*.pkl")
    E = load("ext_A_*.pkl")
    core = [d for d in data.CORE_ORDER if d in RA]
    ext = [d for d in data.EXT_ORDER if d in E]
    out = {}
    base = pd.concat([ds_means(RA, core, MAIN, "acc"), ds_means(E, ext, MAIN, "acc")])
    draws = {0: ({d: E[d] for d in CAPPED}, list(range(5)))}
    for s in (1, 2, 3, 4):
        Rd = load(f"extdraw{s}_A_*.pkl", RES2)
        if all(d in Rd for d in CAPPED):
            draws[s] = (Rd, list(range(5)))
    from scipy.stats import rankdata, friedmanchisquare, spearmanr
    rows, per = [], {d: {} for d in CAPPED}
    for s, (Rd, folds) in draws.items():
        pooled = base.copy()
        sub = ds_means(Rd, CAPPED, MAIN, "acc", folds)
        for d in CAPPED:
            pooled.loc[d, MAIN] = sub.loc[d, MAIN].values
            per[d][s] = sub.loc[d].to_dict()
        Rk = np.vstack([rankdata(-r) for r in pooled[MAIN].values])
        fam = []
        for b in BASEL:
            r = S2.paired(pooled["CASE"].values, pooled[b].values)
            r.update(A="CASE", B=b)
            fam.append(r)
        fam = S2.family(fam)
        rows.append(dict(draw=s, case_rank=float(Rk.mean(0)[-1]),
                         best_single=MAIN[int(np.argmin(Rk.mean(0)[:-1]))],
                         friedman_p=float(friedmanchisquare(*pooled[MAIN].values.T).pvalue),
                         gain_vs_catboost=float((pooled["CASE"] - pooled["CatBoost"]).mean()),
                         max_p_holm=float(max(r["p_holm"] for r in fam)),
                         n_sig=int(sum(r["p_holm"] < 0.05 for r in fam)),
                         wil=fam,
                         capped_gain_vs_best=float((sub["CASE"] - sub[BASEL].max(1)).mean())))
    out["draws"] = rows
    out["n_draws"] = len(rows)
    sd = {d: {m: float(np.std([per[d][s][m] for s in per[d]], ddof=1)) if len(per[d]) > 1 else np.nan
              for m in ["CASE", "CatBoost", "LightGBM"]} for d in CAPPED}
    out["between_draw_sd"] = sd
    out["per_draw_acc"] = per
    # sample-size correlation with evaluated and original sizes
    dsi = pd.DataFrame([data.describe(d) for d in base.index]).set_index("dataset")
    gain = base["CASE"] - base[BASEL].max(1)
    for lab, n in (("evaluated", dsi.n), ("original", dsi.n_orig)):
        rho, p = spearmanr(np.log10(n.values), gain.values)
        out[f"spearman_{lab}"] = dict(rho=float(rho), p=float(p))
    abl = pd.concat([ds_means(RA, core, ["CASE", "CASE-H6"], "acc"), ds_means(E, ext, ["CASE", "CASE-H6"], "acc")])
    for lab, n in (("evaluated", dsi.n), ("original", dsi.n_orig)):
        rho, p = spearmanr(np.log10(n.values), (abl["CASE-H6"] - abl["CASE"]).values)
        out[f"spearman_h6_{lab}"] = dict(rho=float(rho), p=float(p))
    # learning curves
    LC = {}
    for fn in sorted(glob.glob(os.path.join(RES2, "lcurve_*.pkl"))):
        r = pickle.load(open(fn, "rb"))
        LC[r["name"]] = r
    recs = []
    for d, r in LC.items():
        for row in r["rows"]:
            for m, P in row["P"].items():
                fm = M.fold_metrics(row["y_test"], P)
                recs.append(dict(dataset=d, rep=row["rep"], n=row["n"], model=m,
                                 acc=fm["acc"], ll=fm["ll"]))
    # learning curves computed on Kaggle arrive as per-row metric tables
    parts = [pd.DataFrame(recs)] if recs else []
    for fn in sorted(glob.glob(os.path.join(RES2, "learning_curves_long*.csv"))):
        t = pd.read_csv(fn)
        parts.append(t[~t.dataset.isin(LC.keys())][["dataset", "rep", "n", "model", "acc", "ll"]])
    if parts:
        singles = ["LR", "SVM", "RF", "XGBoost", "LightGBM", "CatBoost"]
        lc = pd.concat(parts, ignore_index=True).drop_duplicates(["dataset", "rep", "n", "model"])
        lc.to_csv(os.path.join(OUT, "learning_curves_long.csv"), index=False)
        agg = lc.groupby(["dataset", "n", "model"])[["acc", "ll"]].mean().reset_index()
        piv = agg.pivot_table(index=["dataset", "n"], columns="model", values="acc")
        piv["best_single"] = piv[singles].max(1)
        piv["gain_case"] = piv["CASE"] - piv["best_single"]
        piv["gain_h6"] = piv["CASE-H6"] - piv["best_single"]
        piv["gain_case_cat"] = piv["CASE"] - piv["CatBoost"]
        slopes = {}
        for d in piv.index.get_level_values(0).unique():
            sub = piv.loc[d]
            x = np.log2(sub.index.values.astype(float))
            sl = {}
            for g in ("gain_case", "gain_h6", "gain_case_cat"):
                sl[g] = float(np.polyfit(x, sub[g].values, 1)[0]) if len(x) >= 3 else np.nan
            slopes[d] = sl
        sdf = pd.DataFrame(slopes).T
        from scipy.stats import wilcoxon
        tests = {}
        for g in sdf.columns:
            v = sdf[g].dropna().values
            tests[g] = dict(median_slope=float(np.median(v)), n_pos=int((v > 0).sum()), N=len(v),
                            p=float(wilcoxon(v).pvalue) if len(v) >= 5 else np.nan)
        out["lcurve"] = dict(slopes=slopes, tests=tests,
                             table=piv.reset_index().to_dict(orient="records"))
    NUM["c6"] = out


# ------------------------------------------------------------------ C7
def c7_automl():
    RA = load("core_A_*.pkl")
    out = {}
    core = [d for d in data.CORE_ORDER if d in RA]
    f10 = list(range(10))
    ref = {k: ds_means(RA, core, ["CASE", "CASE-H6", "CatBoost"], k, f10) for k in ("acc", "ece", "ll")}
    main_rows = {m: dict(folds=10, acc=float(ref["acc"][m].mean()), ece=float(ref["ece"][m].mean()),
                         ll=float(ref["ll"][m].mean())) for m in ("CASE", "CASE-H6", "CatBoost")}
    for m in ("CASE-H6", "CatBoost"):
        main_rows[m]["paired"] = S2.paired(ref["acc"]["CASE"].values, ref["acc"][m].values)
    tp = load("automl_TabPFN_*.pkl")
    if tp:
        k = {key: ds_means(tp, core, ["TabPFN"], key)["TabPFN"] for key in ("acc", "ece", "ll")}
        c = ref["acc"]["CASE"]
        dd = (c - k["acc"]).values
        out["tabpfn"] = dict(mean_case=float(c.mean()), mean_tabpfn=float(k["acc"].mean()),
                             paired=S2.paired(c.values, k["acc"].values),
                             paired_h6=S2.paired(ref["acc"]["CASE-H6"].values, k["acc"].values),
                             tost_1pp=S2.tost_paired_t(dd, 0.01), tost_2pp=S2.tost_paired_t(dd, 0.02),
                             per_dataset=dict(zip(core, dd.tolist())))
        main_rows["TabPFN"] = dict(folds=10, acc=float(k["acc"].mean()), ece=float(k["ece"].mean()),
                                   ll=float(k["ll"].mean()), paired=out["tabpfn"]["paired"])
    out["main_rows"] = main_rows
    runs = {"medium, 30 s (main run)": ("automl_AutoGluon_*.pkl", RES1),
            "medium, 30 s": ("automl_AutoGluon_medium30_*.pkl", RES2),
            "medium, 60 s": ("automl_AutoGluon_medium60_*.pkl", RES2),
            "medium, 300 s": ("automl_AutoGluon_medium300_*.pkl", RES2),
            "best, 60 s": ("automl_AutoGluon_best60_*.pkl", RES2)}
    ag, agacc = {}, {}
    for lab, (pat, root) in runs.items():
        R = {k: v for k, v in load(pat, root).items() if "time_limit" in v or root == RES1}
        if root == RES1:
            R = {k: v for k, v in R.items() if not any(t in v.get("name", "") for t in ("_",))}
        if not all(d in R for d in core):
            continue
        nf = min(len(R[d]["folds"]) for d in core)
        folds = list(range(nf))
        for d in core:  # the AutoML folds must be the main-experiment folds
            for i in folds:
                assert np.array_equal(R[d]["folds"][i][3], RA[d]["folds"][i][3])
        a = ds_means(R, core, ["AutoGluon"], "acc", folds)["AutoGluon"]
        e = ds_means(R, core, ["AutoGluon"], "ece", folds)["AutoGluon"]
        l = ds_means(R, core, ["AutoGluon"], "ll", folds)["AutoGluon"]
        rf = {k: ds_means(RA, core, ["CASE", "CASE-H6", "CatBoost"], k, folds) for k in ("acc", "ll")}
        T = [x for d in core for x in R[d]["T"]["AutoGluon"][:nf]]
        tl = R[core[0]].get("time_limit", 30)
        agacc[lab] = (a, l, nf)
        ag[lab] = dict(folds=nf, mean_acc=float(a.mean()), mean_ece=float(e.mean()),
                       mean_ll=float(l.mean()), case_acc=float(rf["acc"]["CASE"].mean()),
                       h6_acc=float(rf["acc"]["CASE-H6"].mean()), cat_acc=float(rf["acc"]["CatBoost"].mean()),
                       case_ll=float(rf["ll"]["CASE"].mean()),
                       paired=S2.paired(rf["acc"]["CASE"].values, a.values),
                       paired_h6=S2.paired(rf["acc"]["CASE-H6"].values, a.values),
                       paired_cat=S2.paired(rf["acc"]["CatBoost"].values, a.values),
                       paired_ll=S2.paired(rf["ll"]["CASE"].values, l.values, lower_better=True),
                       median_time=float(np.median(T)), max_time=float(np.max(T)), time_limit=tl,
                       frac_used_over_90pct=float(np.mean(np.array(T) > 0.9 * tl)),
                       per_dataset_acc=a.to_dict())
    if "medium, 30 s" in agacc:
        a30, l30, nf = agacc["medium, 30 s"]
        for lab in ("medium, 60 s", "medium, 300 s", "best, 60 s"):
            if lab in agacc:
                a, l, _ = agacc[lab]
                ag[lab]["vs_30s_acc"] = S2.paired(a.values, a30.values)
                ag[lab]["vs_30s_ll"] = S2.paired(l.values, l30.values, lower_better=True)
    out["autogluon"] = ag
    tf = os.path.join(RES2, "timing_iso.pkl")
    if os.path.exists(tf):
        T = pickle.load(open(tf, "rb"))
        tim = {m: float(np.median([r[m] for d in T for r in T[d]])) for m in ("CatBoost", "CASE", "CASE-H6")}
        for meth, pat in (("TabPFN", "automl_TabPFN_iso_*.pkl"), ("AutoGluon", "automl_AutoGluon_iso_*.pkl")):
            R = load(pat, RES2)
            if R:
                tim[meth] = float(np.median([x for d in R for x in R[d]["T"][meth]]))
        out["isolated_median_time"] = tim
        out["isolated_per_dataset"] = {d: {m: float(np.median([r[m] for r in T[d]]))
                                           for m in ("CatBoost", "CASE", "CASE-H6")} for d in T}
        Ri = load("automl_AutoGluon_iso_*.pkl", RES2)
        if Ri and all(d in Ri for d in core):
            a = ds_means(Ri, core, ["AutoGluon"], "acc", f10)["AutoGluon"]
            out["ag_iso"] = dict(mean_acc=float(a.mean()), paired=S2.paired(ref["acc"]["CASE"].values, a.values))
    NUM["c7"] = out


def main(parts):
    global NUM
    fn = os.path.join(OUT, "numbers2.json")
    if os.path.exists(fn):
        NUM.update(json.load(open(fn)))
    funcs = {"c4": None, "c1": c1_clean_core, "c2": c2_calibration, "c3": c3_ext_tuned,
             "c5": c5_encoding, "c6": c6_draws_and_size, "c7": c7_automl}
    for part in parts:
        if part == "c4":
            flat = c4_contrasts()
            c4_table(flat)
            c4_perdataset()
            continue
        try:
            funcs[part]()
            print("done", part)
        except Exception as ex:  # partial results while experiments are running
            import traceback
            traceback.print_exc()
            print("skipped", part, repr(ex))
    json.dump(NUM, open(fn, "w"), indent=1, default=float)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or ["c4", "c1", "c2", "c3", "c5", "c6", "c7"])
