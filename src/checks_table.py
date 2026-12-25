"""python checks_table.py pre2020.parquet output_folder     (the numbers of checks.py at full precision)"""
import sys

import numpy as np
import pandas as pd

import checks as ck

d = pd.read_parquet(sys.argv[1]); out = sys.argv[2]
c = d.groupby("cohort").agg(eligible=("id", "size"), returned=("returned", "sum"), return_rate=("returned", "mean"))
d = d[d.returned].reset_index(drop=True)
c["first_returning_cohort"] = d.drop_duplicates("id").groupby("cohort").size(); c.to_csv(f"{out}/cohorts.csv")
s = d[d.cohort.isin([2014, 2017])]
X, t, y = s[ck.COVARIATES].to_numpy(float), (s.cohort == 2017).to_numpy(float), s.chg.to_numpy()
rows = [("annual adjusted drift", *ck.drift(d)), ("2017 adjusted placebo", *ck.corrected_placebo(d)), ("2017 vs 2014 OLS", *ck.ols(X, t, y, s.id)),
        ("2017 vs 2014 causal forest", *ck.forest(X, t, y)[0])]
pd.DataFrame(rows, columns=["check", "estimate", "lo", "hi"]).to_csv(f"{out}/checks.csv", index=False)
ck.dropout_sim(d).to_csv(f"{out}/dropout_draws.csv", index=False)
print(pd.read_csv(f"{out}/checks.csv").round(2).to_string(index=False))
