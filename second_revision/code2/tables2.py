"""tables2.py -- LaTeX tables for the second revision, from out2/numbers2.json."""
import json
import os
import re

OUT = "/home/claude/work/out2"
TAB = os.path.join(OUT, "tables")
N = json.load(open(os.path.join(OUT, "numbers2.json")))
SHORT = {"contraceptive_method": "CMC", "car_evaluation": "Car", "yeast": "Yeast",
         "wine_quality_red": "Wine-red", "mfeat_fourier": "Mfeat-fou", "segmentation": "Segment",
         "splice": "Splice", "kr_vs_kp": "KR-vs-KP", "hypothyroid": "Hypothyroid",
         "spambase": "Spambase", "churn": "Churn", "phoneme": "Phoneme", "page_blocks": "Page-blocks",
         "satimage": "Satimage", "magic": "MAGIC", "adult": "Adult", "Horse": "Horse Colic",
         "Ecoli": "E.coli"}


def p(x):
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def d(x, nd=4):
    return f"{x:+.{nd}f}"


def ci(c, nd=4):
    return f"[{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]"


def wtl(r):
    return f"{r['wins']}/{r['ties']}/{r['losses']}"


def two(a, b, align="c"):
    """Two-line cell (makecell); the braces stop a leading '[' being read as an optional argument."""
    return r"\makecell[" + align + "]{" + a + r"\\{" + b + "}}"


def fit(lines):
    """Set a full-width tabular* at natural width in \\widetabbox and shrink it to the text width only if
    it is wider (\\fitwidetab, defined in the manuscript preamble). As in the first revision, the lrbox is
    filled before the table float, because the journal class rewrites tabular environments inside it."""
    start = r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}"
    if not any(x.startswith(start) for x in lines):
        return lines
    a = next(k for k, x in enumerate(lines) if x.startswith(start))
    b = lines.index(r"\end{tabular*}")
    size, spec = lines[a - 1], lines[a][len(start):-1]
    box = ([r"\begin{lrbox}{\widetabbox}" + size + "%", r"\begin{tabular}{@{}" + spec + "@{}}"]
           + lines[a + 1:b] + [r"\end{tabular}%", r"\end{lrbox}"])
    t0 = lines.index(r"\begin{table}[t]")
    return (lines[:t0] + box + lines[t0:a - 1]
            + [r"\begin{tabular}{@{}c@{}}\fitwidetab\end{tabular}"] + lines[b + 1:])


def minus(text):
    """Typeset a negative number written in text mode (-0.0012) with a proper minus sign;
    math ($...$) is left alone."""
    parts = re.split(r"(\$[^$]*\$)", text)
    return "".join(x if k % 2 else re.sub(r"(?<![\w\\-])-(?=\d)", r"$-$", x) for k, x in enumerate(parts))


def write(name, lines):
    open(os.path.join(TAB, name + ".tex"), "w").write(minus("\n".join(fit(lines))))


def table_c1():
    c = N["c1"]
    L = [r"\begin{table}[t]",
         r"\caption{Tuned stacks with base-model selection repeated inside every stacking partition "
         r"(``partition-wise'', Algorithm~\ref{alg:protocol}) versus the protocol of the first revision, in which the "
         r"configuration of each base model was selected once on the whole outer training fold and then "
         r"used to produce the out-of-fold meta-features (``fold-wise''). Core suite, outer 5-fold split of "
         f"repeat~1 ({sum(1 for _ in range(c['clean_vs_r1'][0]['n_folds']))} paired outer folds over {len(c['order'])} datasets); final base models and validation meta-features "
         r"are identical in both protocols. $\Delta$: partition-wise $-$ fold-wise (log-loss: fold-wise $-$ "
         r"partition-wise, so positive favours partition-wise); dataset-level 95\% bootstrap CI; W/T/L over "
         r"datasets; $p$: Wilcoxon over datasets.}\label{tab:clean_hpo}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llcccccc}", r"\toprule",
         r"Stack & Metric & Fold-wise & Partition-wise & \makecell{$\Delta$\\{[95\% CI]}} & \makecell{W/T/L\\(datasets)} & \makecell{W/T/L\\(folds)} & $p$ \\",
         r"\midrule"]
    for r in c["clean_vs_r1"]:
        nd = 4
        L.append(f"{r['label']} & {'Accuracy' if r['metric']=='acc' else 'Log-loss'} & {r['r1']:.{nd}f} & "
                 f"{r['clean']:.{nd}f} & {two(d(r['mean'], nd), ci(r['ci'], nd))} & {wtl(r)} & "
                 f"{r['fold_w']}/{r['fold_t']}/{r['fold_l']} & {p(r['p'])} \\\\")
    L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("clean_hpo", L)


def table_tuned_core():
    """Round-one Table 11 layout; CASE and CASE-H6 rows now use partition-wise selection."""
    c = N["c1"]
    ar, tv = c["tuned_avg_rank"], c["tuned_vs_fixed"]
    idp = c["tuned_iman_davenport"]
    L = [r"\begin{lrbox}{\widetabbox}\scriptsize\setlength{\tabcolsep}{3pt}%",
         r"\begin{tabular}{lccccccc}", r"\toprule",
         r"Model & Fixed & Tuned & $\Delta$ & W/T/L & $p$ & Rank (tuned) & Fixed sel. \\", r"\midrule"]
    for m in ["LR", "SVM", "kNN", "RF", "XGBoost", "LightGBM", "CatBoost", "MLP", "CASE", "CASE-H6"]:
        r = tv[m]
        rank = f"{ar[m]:.2f}" if m in ar else "--"
        fs = f"{r['fixed_selected']:.2f}" if r["fixed_selected"] is not None else "--"
        L.append(f"{m} & {r['fixed']:.4f} & {r['tuned']:.4f} & {r['d']:+.4f} & {r['w']}/{r['t']}/{r['l']} & "
                 f"{p(r['p'])} & {rank} & {fs} \\\\")
    L += [r"\midrule",
          r"\multicolumn{8}{@{}l}{Friedman (tuned, $k=9$): $\chi^2_F=" + f"{c['tuned_friedman_chi2']:.2f}" + r"$, $p=" +
          f"{c['tuned_friedman_p']:.3f}" + r"$; Iman--Davenport $F_F=" + f"{idp['F']:.2f}" + r"$, $p=" + f"{idp['p']:.3f}" + r"$.} \\",
          r"\botrule", r"\end{tabular}%", r"\end{lrbox}",
          r"\begin{table}[t]",
          r"\caption{Nested-CV hyper-parameter optimisation (core suite, Protocol~A, outer 5-fold split of repeat~1, "
          r"paired with the fixed-configuration results on the same folds). Inner loop: random search over 10 "
          r"configurations (the fixed configuration of Table~\ref{tab:hyperparams} plus nine samples from the space "
          r"in Table~\ref{tab:hpspace}) scored by 3-fold log-loss on the outer training fold only. Fixed/Tuned: mean "
          r"accuracy over the ten datasets; W/T/L: datasets on which tuning helps/ties/hurts; $p$: Wilcoxon tuned vs.\ "
          r"fixed; Rank: average accuracy rank among the nine tuned models; Fixed sel.: fraction of outer folds in which "
          r"the fixed configuration was selected. CASE and CASE-H6 are built from the tuned base models of each outer "
          r"fold with partition-wise selection (Algorithm~\ref{alg:protocol}); the first revision's fold-wise values "
          r"are compared in Table~\ref{tab:clean_hpo}.}\label{tab:hpo}",
          r"\begin{tabular}{@{}c@{}}\resizebox{\textwidth}{!}{\usebox{\widetabbox}}\end{tabular}",
          r"\end{table}"]
    write("hpo", L)


def table_c2():
    c = N["c2"]
    names = {"core": "Core suite, CASE base set (10 datasets $\\times$ 25 folds)",
             "core_h6": "Core suite, CASE-H6 base set (10 $\\times$ 25)",
             "ext": "Extended suite, CASE base set (16 datasets $\\times$ 5 folds)"}
    lab = {("Stack+Platt (clean)", "Stack"): "Platt (refit scores) $-$ none",
           ("Stack+Iso (clean)", "Stack"): "Isotonic (refit scores) $-$ none",
           ("CASE", "Stack-avg3"): two("CASE $-$ its three", "uncalibrated meta-learners", "l"),
           ("Stack-avg3", "Stack"): two("3 meta-learners on 2/3 $-$", "1 meta-learner on all", "l"),
           ("CASE", "Stack"): two("CASE $-$ Stack", "(Table~\\ref{tab:ablation})", "l")}
    L = [r"\begin{table}[t]",
         r"\caption{Calibration study (Algorithm~\ref{alg:protocol}). Each row is a paired contrast of "
         r"raw differences (A $-$ B; negative log-loss, Brier and ECE differences favour A) averaged over "
         r"datasets, with dataset-level 95\% bootstrap CIs and Holm-adjusted Wilcoxon $p$ over the five "
         r"contrasts of each block and metric. ``Refit scores'': the calibrator is fitted on all $n_{\text{tr}}$ "
         r"scores obtained by refitting the whole stacking pipeline inside three calibration partitions and is "
         r"applied to the \emph{same} meta-learner as Stack, so the first two rows isolate calibration. CASE "
         r"(CalibratedClassifierCV, $\texttt{cv}=3$) fits each meta-learner on 2/3 and each Platt map on the "
         r"remaining 1/3 of the OOF meta-features and averages the three.}\label{tab:calib_study}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccc}", r"\toprule",
         r"Contrast (A $-$ B) & \makecell{$\Delta$ log-loss ($p_{\text{Holm}}$)\\{[95\% CI]}} & \makecell{$\Delta$ Brier ($p_{\text{Holm}}$)\\{[95\% CI]}} & "
         r"\makecell{$\Delta$ ECE ($p_{\text{Holm}}$)\\{[95\% CI]}} & \makecell{$\Delta$ acc.\\($p_{\text{Holm}}$)} \\", r"\midrule"]
    for tag in ("core", "core_h6", "ext"):
        if tag not in c:
            continue
        o = c[tag]
        L.append(r"\multicolumn{5}{@{}l}{\textit{" + names[tag] + r"}} \\")
        for i, key in enumerate(o["ll"]):
            a, b = key["A"], key["B"]
            cells = []
            for met, nd in (("ll", 4), ("brier", 4), ("ece", 4)):
                r = o[met][i]
                cells.append(two(f"{r['raw_mean']:+.{nd}f} ({p(r['p_holm'])})", ci(r['raw_ci'], nd)))
            r = o["acc"][i]
            cells.append(two(f"{r['raw_mean']:+.4f}", f"({p(r['p_holm'])})"))
            L.append(f"{lab[(a, b)]} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule" if tag != "ext" else "")
    L = [x for x in L if x != ""]
    if L[-1] == r"\midrule":
        L.pop()
    L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("calib_study", L)


def table_c3():
    c = N["c3"]
    L = [r"\begin{table}[t]",
         r"\caption{Nested tuning on the extended suite (" + f"{c['N']} datasets, outer folds 1--{c['n_outer']} of "
         r"repeat~1, paired with the fixed-configuration results on the same folds). Selection: ten candidates per "
         r"model by log-loss on one stratified 25\% hold-out of the training data; repeated inside every stacking "
         r"partition for the stacks (Table~\ref{tab:budget}). Left: tuned $-$ fixed for each model (log-loss sign "
         r"flipped so that positive favours tuning). Right: tuned CASE and tuned CASE-H6 against each tuned single "
         r"model (accuracy), Holm-adjusted over the six comparisons; Table~\ref{tab:tuned_contrasts} gives these "
         r"contrasts with CIs, for log-loss, and pooled over both suites. Rank: average accuracy rank among the six tuned "
         r"single models and tuned CASE (Friedman " + ("$p<0.001$" if c["tuned_friedman_p"] < 0.001 else f"$p={c['tuned_friedman_p']:.3f}$") + r").}\label{tab:hpo_ext}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Tuned $-$ fixed} & & \multicolumn{2}{c}{\makecell{Tuned stack $-$\\tuned model (acc.)}} \\",
         r"\cmidrule{3-5}\cmidrule{7-8}",
         r"Model & \makecell{Acc.\\(tuned)} & \makecell{$\Delta$ acc.\\{[95\% CI]}} & \makecell{$\Delta$ log-loss\\{[95\% CI]}} & \makecell{$p_{\text{Holm}}$\\(acc.)} & \makecell{Rank\\(tuned)} & \makecell{CASE: $\Delta$\\($p_{\text{Holm}}$)} & \makecell{CASE-H6: $\Delta$\\($p_{\text{Holm}}$)} \\",
         r"\midrule"]
    ta = {r["model"]: r for r in c["tuned_vs_fixed_acc"]}
    tl = {r["model"]: r for r in c["tuned_vs_fixed_ll"]}
    vc = {r["B"].replace(" (tuned)", ""): r for r in c["CASE_vs_tuned_acc"]}
    vh = {r["B"].replace(" (tuned)", ""): r for r in c["CASE-H6_vs_tuned_acc"]}
    ar = c["tuned_avg_rank"]
    for m in ["LR", "SVM", "RF", "XGBoost", "LightGBM", "CatBoost", "SoftVote", "Stack", "CASE", "CASE-H6"]:
        a, l = ta[m], tl[m]
        right = (f"{two(d(vc[m]['mean']), '(' + p(vc[m]['p_holm']) + ')')} & {two(d(vh[m]['mean']), '(' + p(vh[m]['p_holm']) + ')')}"
                 if m in vc else "-- & --")
        rk = f"{ar[m]:.2f}" if m in ar else "--"
        if m == "SoftVote":
            L.append(r"\midrule")
        L.append(f"{m} & {c['tuned_mean_acc'][m]:.4f} & {two(d(a['mean']), ci(a['ci']))} & {two(d(l['mean'], 3), ci(l['ci'], 3))} & "
                 f"{p(a['p_holm'])} & {rk} & {right} \\\\")
    L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("hpo_ext", L)


def table_budget():
    L = [r"\begin{table}[t]",
         r"\caption{Search budget and selection metric of every tuned method. Candidates: the fixed "
         r"configuration of Table~\ref{tab:hyperparams} plus nine seeded random draws from the space of "
         r"Table~\ref{tab:hpspace}, identical in every fold and partition. Fits per outer fold count model fits "
         r"for selection and refitting (core: 10 candidates $\times$ 3 folds $+$ 1 refit $= 31$ per selection; "
         r"extended: 10 $+$ 1 $= 11$).}\label{tab:budget}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}>{\raggedright\arraybackslash}p{2.6cm}l>{\raggedright\arraybackslash}p{3.7cm}>{\raggedright\arraybackslash}p{1.6cm}>{\raggedright\arraybackslash}p{2.6cm}}", r"\toprule",
         r"Method & Suite & Selection data & Selection metric & Fits per outer fold \\", r"\midrule",
         r"Each single model & core & 3-fold stratified CV of the outer training fold & mean log-loss & 31 \\",
         r"Each single model & extended & 25\% stratified hold-out of the outer training fold & log-loss & 11 \\",
         r"CASE, Stack (4 base models) & core & as single models, repeated in each of 3 stacking partitions & mean log-loss & $4\times(31+3\times31)=496$ \\",
         r"CASE-H6, Stack-H6 (6 base models) & core & idem & mean log-loss & $6\times124=744$ \\",
         r"CASE, Stack, SoftVote & extended & as single models, repeated in each of 3 stacking partitions & log-loss & $4\times(11+3\times11)=176$ \\",
         r"CASE-H6, Stack-H6 & extended & idem & log-loss & $6\times44=264$ \\",
         r"Meta-learner and Platt layer & both & not tuned (Table~\ref{tab:hyperparams}) & -- & -- \\",
         r"AutoGluon-Tabular & core & internal (preset and time limit, Table~\ref{tab:automl}) & accuracy (default) & -- \\",
         r"TabPFN v1 & core & none (pre-trained; 16 ensemble members) & -- & -- \\",
         r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("budget", L)


def table_c5():
    c = N["c5"]
    L = [r"\begin{table}[t]",
         r"\caption{Sensitivity to the encoding of multi-level nominal features for the tree models, on the "
         r"nine datasets that have such features (Heart, Horse Colic, German; CMC, KR-vs-KP, Hypothyroid, "
         r"Churn, Adult, Splice), same folds as the main analysis. One-hot: indicator columns for all four trees. "
         r"Native: CatBoost \texttt{cat\_features}, LightGBM \texttt{categorical\_feature}, XGBoost "
         r"\texttt{enable\_categorical}; RF has no native support and receives one-hot columns. LR and SVM are "
         r"unaffected (identical predictions). $\Delta$: alternative $-$ integer codes (accuracy), 95\% CI over "
         r"datasets, Holm over the eight rows of each block. Last rows: CASE against the best tree ensemble "
         r"under the same encoding.}\label{tab:encoding}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccc}", r"\toprule",
         r" & \multicolumn{2}{c}{One-hot} & \multicolumn{2}{c}{Native} \\",
         r"\cmidrule{2-3}\cmidrule{4-5}",
         r"Model & \makecell{$\Delta$ acc.\\{[95\% CI]}} & \makecell{W/T/L\\($p_{\text{Holm}}$)} & \makecell{$\Delta$ acc.\\{[95\% CI]}} & \makecell{W/T/L\\($p_{\text{Holm}}$)} \\",
         r"\midrule"]
    models = ["RF", "XGBoost", "LightGBM", "CatBoost", "SoftVote", "Stack", "CASE", "CASE-H6"]
    blocks = {e: {r["model"]: r for r in c[e]["vs_ordinal_acc"]} for e in ("onehot", "native") if e in c}
    for m in models:
        cells = []
        for e in ("onehot", "native"):
            if e in blocks:
                r = blocks[e][m]
                cells.append(f"{two(d(r['mean']), ci(r['ci']))} & {two(wtl(r), '(' + p(r['p_holm']) + ')')}")
            else:
                cells.append("-- & --")
        L.append(f"{m} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    for m in ["RF", "XGBoost", "LightGBM", "CatBoost"]:
        cells = []
        for e in ("onehot", "native"):
            if e in c:
                r = {x["B"]: x for x in c[e]["CASE_vs_trees_acc"]}[m]
                cells.append(f"{two(d(r['mean']), ci(r['ci']))} & {two(wtl(r), '(' + p(r['p_holm']) + ')')}")
            else:
                cells.append("-- & --")
        L.append(f"CASE $-$ {m} & " + " & ".join(cells) + r" \\")
    L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("encoding", L)


def table_c6():
    c = N["c6"]
    L = [r"\begin{table}[t]",
         r"\caption{Robustness of the pooled fixed-configuration comparison ($N=26$) to the stratified draw "
         r"of the five capped datasets (Phoneme, Page-blocks, Satimage, MAGIC, Adult; 5,000 of 5,404--48,842 "
         r"instances). Draw 0 is the one used in the main analysis. For every draw, the five datasets are "
         r"evaluated on the outer 5-fold split of repeat~1; the other 21 datasets keep their main results. "
         r"Gain: mean accuracy CASE $-$ CatBoost over 26 datasets; Gain (capped): CASE $-$ best single model "
         r"on the five capped datasets; Sig.: baselines from which CASE differs at $p_{\text{Holm}}<0.05$ "
         r"(of eight).}\label{tab:draws}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}ccccccc}", r"\toprule",
         r"Draw & \makecell{CASE\\rank} & \makecell{Best single\\(rank 1 of baselines)} & \makecell{Friedman\\$p$} & \makecell{Gain vs\\CatBoost} & \makecell{Gain\\(capped)} & \makecell{Sig.\\(max $p_{\text{Holm}}$)} \\",
         r"\midrule"]
    for r in c["draws"]:
        L.append(f"{r['draw']} & {r['case_rank']:.2f} & {r['best_single']} & {p(r['friedman_p'])} & "
                 f"{d(r['gain_vs_catboost'])} & {d(r['capped_gain_vs_best'])} & {r['n_sig']}/8 ({p(r['max_p_holm'])}) \\\\")
    L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("draws", L)


def table_c7():
    c = N["c7"]
    mr, ag = c["main_rows"], c.get("autogluon", {})
    iso = c.get("isolated_median_time", {})
    def t(x):
        return f"{x:.2f}" if x is not None else "--"
    L = [r"\begin{table}[t]",
         r"\caption{Comparison with AutoGluon-Tabular~\cite{erickson2020} and TabPFN~\cite{hollmann2023} on the "
         r"core suite (means over the ten datasets of per-dataset means). Upper block: the ten paired outer folds of "
         r"the first two repetitions. Lower block: AutoGluon budget sensitivity on the first five of these folds, "
         r"each fit restricted to one CPU core (four fits running concurrently on a four-core machine). $\Delta$: "
         r"paired accuracy difference CASE $-$ method on the same folds, with dataset-level 95\% bootstrap CI and "
         r"Wilcoxon $p$. Time: median end-to-end wall-clock time per outer fold (preprocessing, all fits including "
         r"the inner OOF fits of the stacks, prediction); upper block measured in isolated runs (no other process on "
         r"the machine; Section~\ref{subsec:repro}), lower block under the stated one-core restriction. Versions: "
         r"AutoGluon~1.6.3, TabPFN~0.1.11 (v1 checkpoint, 16 ensemble members). $^{a}$The \texttt{medium\_quality} "
         r"predictions at 30, 60 and 300\,s are identical, i.e.\ the time limit did not change any fitted model; "
         r"the time shown is that of the 300-s run.}\label{tab:automl}",
         r"\footnotesize\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccc}", r"\toprule",
         r"Method & Acc. & ECE & Log-loss & \makecell{CASE $-$ method: $\Delta$ acc. ($p$)\\{[95\% CI]}} & \makecell{Time\\(s)} \\",
         r"\midrule",
         r"\multicolumn{6}{@{}l}{\textit{Ten paired folds}} \\"]
    rows = [("CASE", "CASE", iso.get("CASE")), ("CASE-H6", "CASE-H6", iso.get("CASE-H6")),
            ("CatBoost", "CatBoost", iso.get("CatBoost")), ("TabPFN", "TabPFN v1", iso.get("TabPFN"))]
    for key, name, tt in rows:
        if key not in mr:
            continue
        r = mr[key]
        pr = r.get("paired")
        cell = two(f"{d(pr['mean'])} ({p(pr['p'])})", ci(pr['ci'])) if pr else "--"
        L.append(f"{name} & {r['acc']:.4f} & {r['ece']:.3f} & {r['ll']:.3f} & {cell} & {t(tt)} \\\\")
    if "medium, 30 s (main run)" in ag:
        a = ag["medium, 30 s (main run)"]
        L.append(f"AutoGluon, medium, 30\\,s & {a['mean_acc']:.4f} & {a['mean_ece']:.3f} & {a['mean_ll']:.3f} & "
                 f"{two(d(a['paired']['mean']) + ' (' + p(a['paired']['p']) + ')', ci(a['paired']['ci']))} & {t(iso.get('AutoGluon'))} \\\\")
    blk = [k for k in ("medium, 30 s", "medium, 60 s", "medium, 300 s", "best, 60 s") if k in ag]
    if blk:
        L += [r"\midrule", r"\multicolumn{6}{@{}l}{\textit{AutoGluon budget sensitivity, first five folds "
              r"(CASE on these folds: " + f"{ag[blk[0]]['case_acc']:.4f}" + r")}} \\"]
        same = [k for k in blk if k.startswith("medium") and
                ag[k]["per_dataset_acc"] == ag["medium, 30 s"]["per_dataset_acc"]]
        if len(same) > 1:  # identical predictions at all medium budgets: one row
            ag["medium, 30 s"]["_label"] = ("AutoGluon, medium, " + "/".join(k.split(", ")[1].replace(" s", "")
                                            for k in same) + "\\,s$^{a}$")
            ag["medium, 30 s"]["_time"] = ag[same[-1]]["median_time"]
            blk = ["medium, 30 s"] + [k for k in blk if k not in same]
        for k in blk:
            a = ag[k]
            preset, budget = k.split(", ")
            nm = a.get("_label") or f"AutoGluon, {'medium' if preset == 'medium' else 'best'}, {budget.replace(' s', '')}\\,s"
            L.append(f"{nm} & {a['mean_acc']:.4f} & {a['mean_ece']:.3f} & {a['mean_ll']:.3f} & "
                     f"{two(d(a['paired']['mean']) + ' (' + p(a['paired']['p']) + ')', ci(a['paired']['ci']))} & {a.get('_time', a['median_time']):.1f} \\\\")
    L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("automl", L)


def table_tuned_contrasts():
    c = N["c3"]
    singles = ["LR", "SVM", "RF", "XGBoost", "LightGBM", "CatBoost"]
    L = [r"\begin{table}[t]",
         r"\caption{Tuned stacks against each tuned single model: complete paired results behind "
         r"Section~\ref{subsec:res_ext}. Extended suite: " + f"{c['N']}" + r" datasets, outer folds 1--"
         + f"{c['n_outer']}" + r" of repeat~1 (Table~\ref{tab:hpo_ext}). Pooled: " + f"{c['pooled_N']}"
         + r" datasets; core suite: partition-wise tuned stacks (Table~\ref{tab:clean_hpo}) and tuned single "
         r"models (Table~\ref{tab:hpo}), outer 5-fold split of repeat~1; extended suite as above. $\Delta$: "
         r"stack $-$ model for accuracy and model $-$ stack for log-loss, so that a positive value favours the "
         r"stack; 95\% bootstrap CI over datasets; $p_{\text{Holm}}$: Wilcoxon signed-rank test, "
         r"Holm-adjusted over the six single models for each stack, metric and suite. Budgets and "
         r"selection metrics: Table~\ref{tab:budget}.}\label{tab:tuned_contrasts}",
         r"\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Tuned CASE} & \multicolumn{2}{c}{Tuned CASE-H6} \\",
         r"\cmidrule{2-3}\cmidrule{4-5}",
         r"\makecell[l]{Tuned\\single model} & \makecell{$\Delta$ acc. ($p_{\text{Holm}}$)\\{[95\% CI]}} & "
         r"\makecell{$\Delta$ log-loss ($p_{\text{Holm}}$)\\{[95\% CI]}} & "
         r"\makecell{$\Delta$ acc. ($p_{\text{Holm}}$)\\{[95\% CI]}} & "
         r"\makecell{$\Delta$ log-loss ($p_{\text{Holm}}$)\\{[95\% CI]}} \\", r"\midrule"]
    blocks = [("", f"Extended suite ($N={c['N']}$)"),
              ("pooled_", f"Core and extended suites pooled ($N={c['pooled_N']}$)")]
    for k, (pre, title) in enumerate(blocks):
        if k:
            L.append(r"\midrule")
        L.append(r"\multicolumn{5}{@{}l}{\textit{" + title + r"}} \\")
        tab = {}
        for ref in ("CASE", "CASE-H6"):
            for key in ("acc", "ll"):
                tab[(ref, key)] = {r["B"].replace(" (tuned)", ""): r for r in c[f"{pre}{ref}_vs_tuned_{key}"]}
        for m in singles:
            cells = []
            for ref in ("CASE", "CASE-H6"):
                for key in ("acc", "ll"):
                    r = tab[(ref, key)][m]
                    cells.append(two(f"{d(r['mean'])} ({p(r['p_holm'])})", ci(r["ci"])))
            L.append(f"{m} & " + " & ".join(cells) + r" \\")
    L += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    write("tuned_contrasts", L)


if __name__ == "__main__":
    for f in (table_c1, table_tuned_core, table_c2, table_c3, table_tuned_contrasts, table_budget, table_c5, table_c6, table_c7):
        try:
            f()
            print("ok", f.__name__)
        except Exception as ex:
            print("skip", f.__name__, repr(ex))
