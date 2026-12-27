"""The registered analysis of the 2020 break. It refuses to build the 2020 cohort without a link to the published plan (PREREGISTRATION.md).

    python confirm.py openpowerlifting_2026-12-19.parquet --placebo 2017 --out results_confirm        (test on years without a break)
    python confirm.py openpowerlifting_2026-12-19.parquet --registration https://doi.org/10.5281/zenodo.XXXXXXX --out results_confirm
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from checks import trimming_bounds
from fb_common import COVARIATES, PFN, cohort, connect

PLACEBO = (2014, 2015, 2016, 2017)
BANDS = {"under 23": (0, 23), "23 to 34": (23, 35), "35 or over": (35, 200)}
Z95 = 1.96


def terms(X, ref):
    """Standardised covariates and the squares of those that are not yes/no; the reference years set the scale."""
    Z = (X - ref.mean(0)) / np.where(ref.std(0) > 0, ref.std(0), 1)
    many = [j for j in range(X.shape[1]) if len(np.unique(ref[:, j])) > 2]
    return np.column_stack([Z, Z[:, many] ** 2])


def yearly_change(p):
    """Change in the adjusted outcome per cohort year in years without a break, clustered by lifter."""
    X = p[COVARIATES].to_numpy(float)
    r = sm.OLS(p.chg.to_numpy(), sm.add_constant(np.column_stack([p.cohort - p.cohort.mean(), terms(X, X)]))).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(p.id)[0]})
    return float(r.params[1]), float(r.bse[1])


def forest_att(X, t, y, groups, seed=0, n_jobs=-1):
    """Average effect among the lifters of the break year: causal forest, 500 trees, cross-fitted by lifter."""
    from econml.dml import CausalForestDML
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    kw = dict(n_estimators=200, min_samples_leaf=20, n_jobs=n_jobs, random_state=seed)
    f = CausalForestDML(model_y=RandomForestRegressor(**kw), model_t=RandomForestClassifier(**kw), discrete_treatment=True,
                        n_estimators=500, random_state=seed, n_jobs=n_jobs, cv=GroupKFold(2))
    f.fit(y, t, X=X, groups=groups)
    return float(np.ravel(f.att_(T=1))[0]), float(np.ravel(f.att_stderr_(T=1))[0]), f.effect(X).ravel()


def analyse(d, brk, model=None, seed=0, n_jobs=-1, bands=True, seen=None):
    """d: returning lifters of the placebo years and the break year. seen: (eligible, returned) by group for the dropout bounds."""
    t = (d.cohort == brk).to_numpy().astype(int); p = d[t == 0]
    b, sb = yearly_change(p); gap = brk - p.cohort.mean()
    y = d.chg.to_numpy() - np.where(t == 1, 0.0, b * (d.cohort.to_numpy() - brk))            # placebo outcomes moved to the break year
    X, g = d[COVARIATES].to_numpy(float), pd.factorize(d.id)[0]
    out = [("yearly change without a break", b, b - Z95 * sb, b + Z95 * sb, len(p))]
    a, s, _ = forest_att(X, t, y, g, seed, n_jobs); s = np.hypot(s, gap * sb)
    out.append(("MAIN causal forest, trend corrected", a, a - Z95 * s, a + Z95 * s, len(d)))
    A = sm.add_constant(np.column_stack([t, (d.cohort - brk) * (1 - t), terms(X, X[t == 0])]))
    r = sm.OLS(d.chg.to_numpy(), A).fit(cov_type="cluster", cov_kwds={"groups": g})
    out.append(("regression, trend corrected", r.params[1], *r.conf_int()[1], len(d)))
    y0 = d.chg.to_numpy(); u, su = y0[t == 1].mean() - y0[t == 0].mean(), np.sqrt(y0[t == 1].var(ddof=1) / t.sum() + y0[t == 0].var(ddof=1) / (1 - t).sum())
    out.append(("unadjusted, no trend correction", u, u - Z95 * su, u + Z95 * su, len(d)))
    if seen is not None:                                                                    # sensitivity: what if the earlier trend had stopped?
        a, s = forest_att(X, t, d.chg.to_numpy(), g, seed, n_jobs)[:2]; out.append(("causal forest, no trend correction", a, a - Z95 * s, a + Z95 * s, len(d)))
    k = (d.age_missing == 0).to_numpy(); q = d[k]; tk = t[k]; young, old = (q.age_i < 23).to_numpy() * 1.0, (q.age_i >= 35).to_numpy() * 1.0
    A = sm.add_constant(np.column_stack([tk, tk * young, tk * old, young, old, (q.cohort - brk) * (1 - tk), terms(X[k], X[k & (t == 0)])]))
    r = sm.OLS(q.chg.to_numpy(), A).fit(cov_type="cluster", cov_kwds={"groups": g[k]}); c = np.zeros(A.shape[1]); c[3], c[2] = 1, -1; h = r.t_test(c)
    out.append(("H2 regression, 35 or over minus under 23", float(np.ravel(h.effect)[0]), *np.ravel(h.conf_int()), int(k.sum())))
    if model is not None:
        res, cate = model(X, t, y, seed=seed)
        out.append(("CausalPFN, all lifters, trend corrected", cate[t == 1].mean(), *res["CausalPFN"][1:], len(d)))
        for k, (lo, hi) in BANDS.items():
            m = (t == 1) & (d.age_missing == 0).to_numpy() & (d.age_i >= lo).to_numpy() & (d.age_i < hi).to_numpy()
            out.append((f"CausalPFN, age {k}", cate[m].mean(), np.nan, np.nan, int(m.sum())))
    if bands:
        e = {}
        for k, (lo, hi) in BANDS.items():
            m = ((d.age_missing == 0) & (d.age_i >= lo) & (d.age_i < hi)).to_numpy()
            e[k] = forest_att(X[m], t[m], y[m], g[m], seed, n_jobs)[:2]
            sk = np.hypot(e[k][1], gap * sb); out.append((f"causal forest, age {k}", e[k][0], e[k][0] - Z95 * sk, e[k][0] + Z95 * sk, int(m.sum())))
        (a1, s1), (a0, s0) = e["35 or over"], e["under 23"]; s = np.hypot(s1, s0)
        out.append(("causal forest, 35 or over minus under 23", a1 - a0, a1 - a0 - Z95 * s, a1 - a0 + Z95 * s, len(d)))
    if seen is not None:
        T = terms(X, X[t == 0]); T = sm.add_constant(T); res0 = y - T @ np.linalg.lstsq(T[t == 0], y[t == 0], rcond=None)[0]
        n1, k1, n0, k0 = seen                                                               # non-returners have no outcome
        rr = np.concatenate([res0, np.zeros(n1 - k1 + n0 - k0)]); tt = np.concatenate([t, np.ones(n1 - k1, int), np.zeros(n0 - k0, int)])
        lo, hi = trimming_bounds(rr, tt, np.arange(len(rr)) < len(res0)); out.append(("dropout bounds, not an interval", np.nan, lo, hi, len(rr)))
    return pd.DataFrame(out, columns=["quantity", "estimate", "lo", "hi", "records"])


def verdict(lo, hi, limit=2.0):
    if hi < -limit: return "The break left lifters meaningfully weaker"
    if -limit < lo and hi < limit: return "No meaningful lasting loss" + (" (a small loss is likely)" if hi < 0 else "")
    if hi < 0: return "A loss, possibly too small to matter"
    return "The data cannot settle it"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", type=Path); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--placebo", type=int, choices=(2016, 2017)); ap.add_argument("--registration"); ap.add_argument("--without-causalpfn", action="store_true")
    a = ap.parse_args()
    if (a.placebo is None) == (a.registration is None):
        raise SystemExit("Give either --placebo YEAR or --registration LINK.")
    if a.registration and not re.fullmatch(r"https://doi\.org/10\.5281/zenodo\.\d+|https://github\.com/juhanimerilehto/forced-break/releases/tag/v[\w.-]+", a.registration):
        raise SystemExit("The 2020 cohort stays closed: give the link of the published plan, such as https://doi.org/10.5281/zenodo.1234567")
    brk = a.placebo or 2020; con = connect(a.parquet)
    e = pd.concat([cohort(con, y) for y in PLACEBO if y < brk] + [cohort(con, brk)], ignore_index=True)
    t = e.cohort == brk; seen = (int(t.sum()), int((t & e.returned).sum()), int((~t).sum()), int((~t & e.returned).sum()))
    model = None
    if not a.without_causalpfn:
        model = PFN("cuda"); model.est.max_context_length = model.est.num_neighbours = 1 << 15
        import speed
        speed.activate(model)
    r = analyse(e[e.returned].reset_index(drop=True), brk, model, seen=seen); a.out.mkdir(exist_ok=True, parents=True)
    r.to_csv(a.out / f"confirm_{brk}.csv", index=False); m = r[r.quantity.str.startswith("MAIN")].iloc[0]
    with open(a.parquet, "rb") as f: h = hashlib.file_digest(f, "sha256").hexdigest()
    j = dict(break_year=brk, registration=a.registration, data_sha256=h, eligible_and_returned=seen, verdicts={f"limit {k:g}": verdict(m.lo, m.hi, k) for k in (2.0, 1.0, 3.0)},
             verdict_without_trend_correction=verdict(*r.loc[r.quantity == "causal forest, no trend correction", ["lo", "hi"]].iloc[0]))
    (a.out / f"confirm_{brk}.json").write_text(json.dumps(j, indent=1)); print(r.round(2).to_string(index=False)); print(json.dumps(j, indent=1))
