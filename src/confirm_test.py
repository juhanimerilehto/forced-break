"""Known-answer test of confirm.py at the size of the real comparison. Uses years without a break only; the "2020" lifters are made up.

    python confirm_test.py pre2020.parquet confirm_test.csv --reps 100

Placebo side: lifters drawn with replacement, all their records kept, year-to-year wobble around the straight trend removed.
Break side: 8,744 lifters (21,643 eligible, 40.4% returned) drawn with a tilt towards experienced, older and recently active lifters;
their outcome is the outcome expected from their record in 2020 plus another lifter's random deviation plus a known effect.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(k, "2")
import numpy as np
import pandas as pd
import statsmodels.api as sm

from confirm import analyse, terms
from fb_common import COVARIATES

N20, DRIFT = 8744, -0.2138
SCEN = {"no effect": lambda a: np.zeros(len(a)), "uniform -3": lambda a: np.full(len(a), -3.0), "older lose more": lambda a: np.select([a < 23, a < 35], [-1.0, -3.0], -6.0)}
D = None


def load(path):
    global D
    d = pd.read_parquet(path); d = d[d.returned].reset_index(drop=True)
    X = d[COVARIATES].to_numpy(float); A = np.column_stack([np.eye(4)[d.cohort - 2014], terms(X, X)])
    b = np.linalg.lstsq(A, d.chg.to_numpy(), rcond=None)[0]
    d["base"] = terms(X, X) @ b[4:] + b[:4].mean(); d["dev"] = d.chg - A @ b                 # record-based part and random part
    z = lambda v: (v - v.mean()) / v.std()
    w = np.exp(.4 * z(d.exp_y) + .3 * z(d.age_i) - .3 * z(d.since_prev)); d["w"] = w / w.sum()
    D = d, list(d.groupby("id").indices.values())


def one(job):
    rep, name = job; d, units = D; g = np.random.default_rng([2027, rep])
    pick = g.integers(0, len(units), len(units)); i = np.concatenate([units[k] for k in pick]); who = np.repeat(np.arange(len(pick)), [len(units[k]) for k in pick])
    p = d.iloc[i].copy(); p["id"] = who; p["chg"] = p.base + p.dev + DRIFT * (p.cohort - 2015.5)
    q = d.iloc[g.choice(len(d), N20, p=d.w.to_numpy())].copy(); q["id"] = np.arange(N20) + len(units); q["cohort"] = 2020
    tau = SCEN[name](q.age_i.to_numpy()); q["chg"] = q.base + d.dev.to_numpy()[g.integers(0, len(d), N20)] + DRIFT * 4.5 + tau
    a, known = q.age_i.to_numpy(), q.age_missing.to_numpy() == 0
    truth = {"MAIN causal forest, trend corrected": tau.mean(), "regression, trend corrected": tau.mean(), "unadjusted, no trend correction": tau.mean(),
             **dict.fromkeys(("H2 regression, 35 or over minus under 23", "causal forest, 35 or over minus under 23"), tau[known & (a >= 35)].mean() - tau[known & (a < 23)].mean())}
    r = analyse(pd.concat([p, q], ignore_index=True), 2020, seed=rep, n_jobs=2, bands=name != "uniform -3")
    return [dict(rep=rep, scenario=name, quantity=w.quantity, truth=truth[w.quantity], estimate=w.estimate, lo=w.lo, hi=w.hi) for w in r.itertuples() if w.quantity in truth]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pre"); ap.add_argument("out"); ap.add_argument("--reps", type=int, default=100); ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args(); rows = []
    with ProcessPoolExecutor(a.workers, initializer=load, initargs=(a.pre,)) as ex:
        for n, f in enumerate(as_completed([ex.submit(one, (r, s)) for r in range(a.reps) for s in SCEN]), 1):
            rows += f.result()
            if n % 10 == 0: pd.DataFrame(rows).to_csv(a.out, index=False); print(n, flush=True)
    d = pd.DataFrame(rows).sort_values(["scenario", "quantity", "rep"]); d.to_csv(a.out, index=False)
    d["err"], d["hit"], d["half"] = d.estimate - d.truth, (d.lo <= d.truth) & (d.truth <= d.hi), (d.hi - d.lo) / 2
    print(d.groupby(["scenario", "quantity"]).agg(n=("rep", "size"), truth=("truth", "mean"), bias=("err", "mean"), rmse=("err", lambda x: (x ** 2).mean() ** .5), cover=("hit", "mean"), half=("half", "mean")).round(3).to_string())
