"""Collect the results of one Kaggle notebook into /kaggle/working/return_<tag>.zip.
Learning-curve predictions are reduced to per-row metrics (learning_curves_long.csv);
the full pickles stay in /kaggle/working/results2 (notebook output)."""
import glob, os, pickle, sys, zipfile, platform, subprocess
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "code2"))
import metrics as M

tag = sys.argv[1]
W = "/kaggle/working"
R = os.path.join(W, "results2")
files = []
recs = []
for fn in sorted(glob.glob(os.path.join(R, "lcurve_*.pkl"))):
    r = pickle.load(open(fn, "rb"))
    for row in r["rows"]:
        for m, P in row["P"].items():
            fm = M.fold_metrics(row["y_test"], P)
            recs.append(dict(dataset=r["name"], rep=row["rep"], n=row["n"], model=m,
                             acc=fm["acc"], ll=fm["ll"], brier=fm["brier"], ece=fm["ece"]))
if recs:
    pd.DataFrame(recs).to_csv(os.path.join(W, "learning_curves_long.csv"), index=False)
    files.append(os.path.join(W, "learning_curves_long.csv"))
files += sorted(glob.glob(os.path.join(R, "cleanhpo_*.pkl")))
files += sorted(glob.glob(os.path.join(R, "automl_*.pkl")))
files += sorted(glob.glob(os.path.join(R, "*.partial")))
files += sorted(glob.glob(os.path.join(W, "logs", "*.log")))
env = os.path.join(W, f"env_{tag}.txt")
with open(env, "w") as fh:
    fh.write(platform.platform() + "\n")
    fh.write(subprocess.run("lscpu | head -20; nproc; free -g", shell=True, capture_output=True, text=True).stdout)
    for py in ("/tmp/v1/bin/python", "/tmp/vag/bin/python"):
        if os.path.exists(py):
            fh.write(subprocess.run(f"uv pip freeze -p {py}", shell=True, capture_output=True, text=True).stdout)
files.append(env)
out = os.path.join(W, f"return_{tag}.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in files:
        z.write(f, os.path.relpath(f, W))
print(out, round(os.path.getsize(out) / 1e6, 2), "MB,", len(files), "files")
