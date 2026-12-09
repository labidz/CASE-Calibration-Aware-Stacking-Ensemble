"""stats2.py -- paired-comparison helpers with full reporting (Reviewer 4, comment 4).

Conventions (identical to the round-1 analysis):
  * per-dataset scores are means over that dataset's outer folds;
  * a difference d_i = score(A) - score(B) (sign flipped for lower-is-better
    metrics so that d_i > 0 always favours A);
  * |d_i| < 1e-12 is a zero (tie); zeros are discarded before the Wilcoxon
    signed-rank test (Wilcoxon's zero method, scipy zero_method="wilcox");
  * equal |d_i| receive average ranks;
  * SciPy 1.18 method="auto": exact null distribution when no ties/zeros and
    n <= 50; with ties and n <= 13 a permutation test over all 2^n sign
    patterns; otherwise the normal approximation with tie correction.
  * Holm's step-down adjustment within a stated family of comparisons.
"""
import numpy as np
from scipy import stats

EPS = 1e-12


def boot_ci(d, n=10000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    a = (1 - level) / 2
    return np.percentile(m, [100 * a, 100 * (1 - a)])


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def paired(a, b, lower_better=False):
    """Full report of one paired contrast A vs B over datasets."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) if lower_better else (a - b)
    nz = np.abs(d) > EPS
    dn = d[nz]
    out = dict(N=len(d), mean=float(d.mean()), median=float(np.median(d)),
               ci=boot_ci(d).tolist(), wins=int((d > EPS).sum()), ties=int((~nz).sum()),
               losses=int((d < -EPS).sum()), n_used=int(nz.sum()))
    if len(dn) == 0:
        out.update(W=np.nan, p=1.0, method="none", r_rb=0.0, tied_abs=False)
        return out
    r = stats.rankdata(np.abs(dn))
    rp, rm = r[dn > 0].sum(), r[dn < 0].sum()
    tied = len(np.unique(np.round(np.abs(dn), 12))) < len(dn)
    res = stats.wilcoxon(dn, zero_method="wilcox")
    if not tied and len(dn) <= 50:
        meth = "exact"
    elif len(dn) <= 13:
        meth = "permutation"
    else:
        meth = "normal approx."
    out.update(W=float(res.statistic), Wplus=float(rp), Wminus=float(rm), p=float(res.pvalue),
               method=meth, r_rb=float((rp - rm) / (rp + rm)), tied_abs=bool(tied))
    return out


def family(rows):
    """rows: list of dicts from paired(); adds Holm-adjusted p within the family."""
    adj = holm([r["p"] for r in rows])
    for r, h in zip(rows, adj):
        r["p_holm"] = float(h)
        r["family_size"] = len(rows)
    return rows


def tost_paired_t(d, margin, alpha=0.05):
    """Two one-sided paired t-tests for equivalence within +/- margin.
    Returns the (1 - 2 alpha) CI of the mean difference and the TOST p-value."""
    d = np.asarray(d, float)
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t_lo = (m + margin) / se
    t_hi = (m - margin) / se
    p_lo = stats.t.sf(t_lo, n - 1)
    p_hi = stats.t.cdf(t_hi, n - 1)
    q = stats.t.ppf(1 - alpha, n - 1)
    ci90 = (m - q * se, m + q * se)
    q2 = stats.t.ppf(0.975, n - 1)
    ci95 = (m - q2 * se, m + q2 * se)
    return dict(mean=float(m), se=float(se), ci90=[float(x) for x in ci90],
                ci95=[float(x) for x in ci95], p_tost=float(max(p_lo, p_hi)), margin=margin)
