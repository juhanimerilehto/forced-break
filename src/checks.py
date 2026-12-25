"""Two checks on pre-2020 data only.

1. Drift: how much does the adjusted outcome change per cohort year when there is no break,
   and does subtracting it remove the false effect in a placebo year?
2. Dropout: do trimming (Lee) bounds contain a known effect when weaker returners drop out?

    python checks.py PRE.parquet
"""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fb_common import COVARIATES, forest, ols


def drift(d):
    X = d[COVARIATES].to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    A = sm.add_constant(np.column_stack([d.cohort - 2015.5, Z]))
    r = sm.OLS(d.chg.to_numpy(), A).fit(cov_type="cluster", cov_kwds={"groups": d.id})
    return r.params[1], *r.conf_int()[1]


def corrected_placebo(d):
    """Treat 2017 as if it were the break year: fit the trend on 2014-2016, extend it, subtract it.
    With no break in 2017 the corrected effect should be close to zero."""
    X = d[COVARIATES].to_numpy(float)
    Z = (X - X.mean(0)) / X.std(0)
    A = sm.add_constant(np.column_stack([d.cohort == 2017, d.cohort - 2014, Z]).astype(float))
    r = sm.OLS(d.chg.to_numpy(), A).fit(cov_type="cluster", cov_kwds={"groups": d.id})
    return r.params[1], *r.conf_int()[1]


def trimming_bounds(r, t, seen):
    """Lee-type bounds on adjusted outcomes r, with exposure t and response indicator seen.
    Assumes the exposure moves response in one direction only."""
    q1, q0 = seen[t == 1].mean(), seen[t == 0].mean()
    a, b = np.sort(r[(t == 1) & seen]), np.sort(r[(t == 0) & seen])
    if q1 <= q0:  # control arm has extra responders: trim it
        k = int(round((1 - q1 / q0) * len(b)))
        lo_c, hi_c = b[:len(b) - k].mean(), b[k:].mean()
        return a.mean() - hi_c, a.mean() - lo_c
    k = int(round((1 - q0 / q1) * len(a)))
    return a[:len(a) - k].mean() - b.mean(), a[k:].mean() - b.mean()


def dropout_sim(d, reps=300, n=6000, effect=-3.0, extra=0.05):
    out = []
    X = d[COVARIATES].to_numpy(float)
    Z = sm.add_constant((X - X.mean(0)) / X.std(0))
    resid = d.chg.to_numpy() - Z @ np.linalg.lstsq(Z, d.chg.to_numpy(), rcond=None)[0]
    for s in range(reps):
        g = np.random.default_rng([7, s])
        i = g.choice(len(d), n, replace=True)
        t = g.random(n) < 0.5
        r = resid[i] + effect * t
        base = g.random(n) < 0.8
        # among the exposed only, the share `extra` who drop out is drawn from the weakest third
        weak = r < np.quantile(r[t], 1 / 3)
        quits = t & weak & (g.random(n) < 3 * extra)
        seen = base & ~quits
        naive = r[t & seen].mean() - r[~t & seen].mean()
        # the effect is constant, so it is also the truth for lifters seen under either condition
        lo, hi = trimming_bounds(r, t.astype(int), seen)
        out.append((naive, lo, hi, effect))
    o = pd.DataFrame(out, columns=["naive", "lo", "hi", "truth"])
    o["covered"] = (o.lo <= o.truth) & (o.truth <= o.hi)
    return o


if __name__ == "__main__":
    p = pd.read_parquet(sys.argv[1])
    d = p[p.returned].reset_index(drop=True)
    print("adjusted drift per cohort year (est, lo, hi):", np.round(drift(d), 2))
    print("2017 as a fake break year after drift correction:", np.round(corrected_placebo(d), 2))
    s = d[d.cohort.isin([2014, 2017])]
    X, t, y = s[COVARIATES].to_numpy(float), (s.cohort == 2017).to_numpy(float), s.chg.to_numpy()
    print("2017 v 2014, three-year gap: OLS", np.round(ols(X, t, y, s.id), 2), "forest", np.round(forest(X, t, y)[0], 2))
    o = dropout_sim(d)
    print("dropout simulation, truth -3: complete-case mean", round(o.naive.mean(), 2),
          "| bounds", o.lo.mean().round(2), o.hi.mean().round(2), "| contain truth", o.covered.mean().round(3))
