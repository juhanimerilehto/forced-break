"""Shared code for 'The forced break': cohorts, covariates and estimators."""
import warnings

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
COVARIATES = ["male", "age_i", "age_missing", "bw", "lt", "lpt", "exp_y", "n_all", "since_prev", "usa"]
CLIP = 40.0  # winsorising limit for the outcome, in 100 x log points


def connect(parquet):
    con = duckdb.connect()
    con.execute(f"""create table m as
        select Name, Sex, Date, min(MeetCountry) mc, max(Age) age,
               min(BodyweightKg) bw, max(TotalKg) total
        from '{parquet}'
        where Event='SBD' and Equipment='Raw' and TotalKg>0 and BodyweightKg>0 and Sex in ('M','F')
        group by Name, Sex, Date""")
    return con


def cohort(con, y, outcome=True):
    """Lifters whose last meet before 15 March y fell in the preceding six months and who had
    at least two meets in the preceding two years. Outcome: first meet 18-36 months after."""
    d = con.sql(f"""
        with p as (select *, row_number() over (partition by Name order by Date desc, Sex desc) rk,
                          count(*) over (partition by Name) n2
                   from m where Date >= date '{y-2}-03-15' and Date < date '{y}-03-15'),
             i as (select * from p where rk=1 and n2>=2 and Date >= date '{y-1}-09-15'),
             pr as (select Name, Date pd, total pt from p where rk=2),
             h as (select Name, min(Date) d0, count(*) n_all from m where Date < date '{y}-03-15' group by 1),
             f as (select Name, min(Date) fd, min_by(total, (Date, total)) ft from m
                   where Date >= date '{y+1}-09-15' and Date < date '{y+3}-03-15' group by Name)
        select i.*, pr.pd, pr.pt, h.d0, h.n_all, f.fd, f.ft
        from i join pr using (Name) join h using (Name) left join f on f.Name = i.Name
        order by i.Name""").df()
    if not outcome:
        d = d.drop(columns="ft")
    d["id"] = pd.util.hash_pandas_object(d.Name, index=False).astype(str)
    d["cohort"] = y
    d["returned"] = d.fd.notna()
    d["male"] = (d.Sex == "M").astype(int)
    d["age_missing"] = d.age.isna().astype(int)
    d["age_i"] = d.age.fillna(26.0)
    d["usa"] = (d.mc == "USA").astype(int)
    d["lt"], d["lpt"] = np.log(d.total), np.log(d.pt)
    d["exp_y"] = (d.Date - d.d0).dt.days / 365.25
    d["since_prev"] = (d.Date - d["pd"]).dt.days
    if outcome:
        d["chg"] = (100 * np.log(d.ft / d.total)).clip(-CLIP, CLIP)
    return d.drop(columns=["Name", "Sex"])


def naive(X, t, y, groups=None):
    return _ols(np.empty((len(t), 0)), t, y, groups)


def ols(X, t, y, groups=None):
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    return _ols(np.column_stack([Z, Z**2]), t, y, groups)


def _ols(Z, t, y, groups):
    A = sm.add_constant(np.column_stack([t, Z]))
    keep = [0, 1] + [j for j in range(2, A.shape[1]) if len(np.unique(A[:, j])) > 2 or j < 2 + Z.shape[1] // 2]
    kw = dict(cov_type="cluster", cov_kwds={"groups": groups}) if groups is not None else dict(cov_type="HC1")
    r = sm.OLS(y, A[:, keep]).fit(**kw)
    return r.params[1], *r.conf_int()[1]


def forest(X, t, y, seed=0, groups=None, n_jobs=2):
    from econml.dml import CausalForestDML
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    kw = dict(n_estimators=200, min_samples_leaf=20, n_jobs=n_jobs, random_state=seed)
    f = CausalForestDML(model_y=RandomForestRegressor(**kw), model_t=RandomForestClassifier(**kw),
                        discrete_treatment=True, n_estimators=500, random_state=seed, n_jobs=n_jobs)
    f.fit(y, t, X=X, groups=groups)
    a, s = float(np.ravel(f.ate_)[0]), float(np.ravel(f.ate_stderr_)[0])
    return (a, a - 1.96 * s, a + 1.96 * s), f.effect(X).ravel()


class PFN:
    """CausalPFN with the weights loaded once. Returns the average effect with two intervals (as shipped, and
    after the package's own temperature calibration) and the individual effects. Calibration changes only
    the interval, not the estimates."""

    def __init__(self, device="cpu"):
        from causalpfn import CATEEstimator
        self.est = CATEEstimator(device=device, verbose=False)
        self.est.load_model()
        self.est.load_model = lambda: None

    def __call__(self, X, t, y, seed=0, calibrate=False):
        import torch
        np.random.seed(seed)
        torch.manual_seed(seed)
        X, t, y = (np.asarray(a, dtype="float32") for a in (X, t, y))
        e = self.est
        e.calibrate = False
        e.fit(X, t, y)
        cate = np.ravel(e.estimate_cate(X))
        out = {"CausalPFN": (float(cate.mean()), *self._interval(X))}
        if calibrate:
            e._calibrate_fn(X=X, t=t, y=y)
            out["CausalPFN calibrated"] = (float(cate.mean()), *self._interval(X))
        return out, cate

    def _interval(self, X):
        ci = self.est.estimate_ate_CI(X, alpha=0.05)
        return tuple(float(np.ravel(ci[k])[0]) for k in ("lower_bound", "upper_bound"))
