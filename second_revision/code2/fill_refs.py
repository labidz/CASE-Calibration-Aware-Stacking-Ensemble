"""Replace @@TAB_*/@@FIG_*/@@ALG_* placeholders in the response letter by the numbers that
LaTeX assigned in the compiled manuscript (read from sn-article.aux), and report the
section numbers that the letter mentions so they can be checked."""
import re
import sys

SRC = "/home/claude/work/paper2/src/"
aux = open(SRC + "sn-article.aux").read()
labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))

MAP = {"TAB_CLEAN": "tab:clean_hpo", "TAB_CALIB": "tab:calib_study", "TAB_BUDGET": "tab:budget",
       "TAB_HPOEXT": "tab:hpo_ext", "TAB_CONTRASTS": "tab:contrasts", "TAB_PERDATASET": "tab:perdataset_h6",
       "TAB_CATDECL": "tab:catdecl", "TAB_ENC": "tab:encoding", "TAB_DRAWS": "tab:draws",
       "FIG_LCURVE": "fig:lcurve", "TAB_HPO": "tab:hpo", "TAB_STATSC": "tab:stats_combined", "TAB_AUTOML": "tab:automl", "FIG_PROTOCOL": "fig:protocol", "ALG_PROTOCOL": "alg:protocol"}
s = open(SRC + "response_r2.tex").read()
for key, lab in MAP.items():
    if lab not in labels:
        sys.exit(f"label {lab} not found in aux")
    s = s.replace(f"@@{key}@@", labels[lab])
open(SRC + "response_r2.tex", "w").write(s)
left = sorted(set(re.findall(r"@@[A-Z0-9_]+@@", s)))
print("left:", left)
for lab in ["subsec:models", "subsec:case", "subsec:variants", "subsec:hpo", "subsec:calib_protocol",
            "subsec:stats", "subsec:repro", "subsec:res_ablation", "subsec:res_calib", "subsec:res_hpo",
            "subsec:res_ext", "subsec:res_enc", "subsec:res_size", "subsec:res_automl", "subsec:res_time",
            "subsec:prep", "tab:hpo", "tab:stats_combined", "tab:automl", "tab:hyperparams", "secC"]:
    print(lab, labels.get(lab))
