"""Collect encoding-sensitivity and extra-draw results into /kaggle/working/return_nb3.zip
(predicted probabilities stored as float32 to keep the archive small)."""
import glob, os, pickle, sys, zipfile, platform, subprocess
import numpy as np
W = "/kaggle/working"
R = os.path.join(W, "results2")
S = os.path.join(W, "slim"); os.makedirs(S, exist_ok=True)
files = []
for fn in sorted(glob.glob(os.path.join(R, "enc*_A_*.pkl")) + glob.glob(os.path.join(R, "extdraw*_A_*.pkl"))):
    r = pickle.load(open(fn, "rb"))
    r["P"] = {m: [np.asarray(p, dtype=np.float32) for p in v] for m, v in r["P"].items()}
    r.pop("oof", None)
    r["p_dtype"] = "float32"
    out = os.path.join(S, os.path.basename(fn)); pickle.dump(r, open(out, "wb")); files.append(out)
files += sorted(glob.glob(os.path.join(W, "logs", "*.log")))
env = os.path.join(W, "env_nb3.txt")
with open(env, "w") as fh:
    fh.write(platform.platform() + "\n")
    fh.write(subprocess.run("lscpu | head -20; nproc; free -g; uv pip freeze -p /tmp/v1/bin/python", shell=True, capture_output=True, text=True).stdout)
files.append(env)
out = os.path.join(W, "return_nb3.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in files:
        z.write(f, os.path.relpath(f, W))
print(out, round(os.path.getsize(out) / 1e6, 2), "MB,", len(files), "files")
