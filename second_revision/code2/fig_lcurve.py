"""Learning-curve figure (Reviewer #4, Comment 6): accuracy difference of CASE and CASE-H6
relative to CatBoost against the training-set size, per dataset (mean over repetitions,
bar = range over repetitions). Reads out2/learning_curves_long.csv written by analyze2.py c6.
Run inside a kernel that has loaded the sci-core-figure-style helpers."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT = os.environ.get("CASE_OUT2DIR", "/home/claude/work/out2")
NAMES = {"hypothyroid": "hypothyroid", "kr_vs_kp": "kr-vs-kp", "splice": "splice",
         "spambase": "spambase", "churn": "churn", "phoneme": "phoneme*",
         "page_blocks": "page-blocks*", "satimage": "satimage*", "magic": "magic*", "adult": "adult*"}


def draw(path_png):
    lc = pd.read_csv(os.path.join(OUT, "learning_curves_long.csv"))
    w = lc.pivot_table(index=["dataset", "rep", "n"], columns="model", values="acc").reset_index()
    w["d_case"] = 100 * (w["CASE"] - w["CatBoost"])
    w["d_h6"] = 100 * (w["CASE-H6"] - w["CatBoost"])
    order = [d for d in NAMES if d in set(w.dataset)]
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.6), sharex=False, sharey=False)
    cols = {"d_case": "#1f5fa8", "d_h6": "#c2571a"}
    labs = {"d_case": "CASE", "d_h6": "CASE-H6"}
    for ax, d in zip(axes.flat, order):
        s = w[w.dataset == d]
        g = s.groupby("n")[["d_case", "d_h6"]]
        mu, lo, hi = g.mean(), g.min(), g.max()
        x = mu.index.values.astype(float)
        ax.axhline(0, color="0.6", lw=0.6, zorder=0)
        for k, off in (("d_case", 0.94), ("d_h6", 1.06)):
            ax.errorbar(x * off, mu[k], yerr=[mu[k] - lo[k], hi[k] - mu[k]], color=cols[k],
                        marker="o", ms=2.8, lw=1.0, elinewidth=0.6, capsize=0, label=labs[k])
        ax.set_xscale("log", base=2)
        ax.set_xlim(180, 11000)
        ax.set_xticks([250, 1000, 4000])
        ax.set_xticklabels(["250", "1k", "4k"])
        ax.set_xticks([500, 2000, 8000], minor=True)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_title(NAMES[d], loc="left")
        ax.margins(y=0.12)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("Acc. diff. vs\nCatBoost (pp)")
    for ax in axes[1, :]:
        ax.set_xlabel("Training size")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path_png)
    return fig
