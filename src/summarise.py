"""python summarise.py simulation_results.csv summary.csv"""
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


def summarise(r):
    r = r.assign(err=r.est - r.truth, held=(r.lo <= r.truth) & (r.truth <= r.hi), width=r.hi - r.lo)
    out = []
    for by in (["n", "method"], ["n", "scenario", "method"]):
        for key, d in r.groupby(by):
            lo, hi = proportion_confint(d.held.sum(), len(d), method="wilson")
            out.append(dict(zip(by, key)) | dict(
                datasets=len(d), bias=d.err.mean(), rmse=np.sqrt((d.err ** 2).mean()), coverage=d.held.mean(),
                coverage_lo=lo, coverage_hi=hi, width=d.width.mean(), individual_error=d.pehe.mean()))
    s = pd.DataFrame(out)
    s["scenario"] = s.scenario.fillna("all")
    return s[["n", "scenario", "method"] + [c for c in s if c not in ("n", "scenario", "method")]]


if __name__ == "__main__":
    s = summarise(pd.read_csv(sys.argv[1]))
    s.to_csv(sys.argv[2], index=False)
    print(s.round(3).to_string(index=False))
