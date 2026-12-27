"""Writes every table and quoted number of the report from results/*.csv, so that text and data cannot drift apart.

    python tools/make_tables.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, T = ROOT / "results", ROOT / "paper" / "tables"
T.mkdir(parents=True, exist_ok=True)
END = "\n\\bottomrule%\n"
num = lambda v, d=1: f"{v:.{d}f}".replace("-", "$-$") if round(v, d) != 0 else f"{0:.{d}f}"
big = lambda v: f"{int(v):,}".replace(",", "\\,")


def save_numbers(v):
    (T / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in v.items()))
    print("\n".join(f"{k}: {x}" for k, x in v.items()))


r = pd.concat([pd.read_csv(R / "simulation_results.csv"), pd.read_csv(R / "all_in_view_results.csv")], ignore_index=True)
c, d, o = pd.read_csv(R / "checks.csv").set_index("check"), pd.read_csv(R / "cohorts.csv"), pd.read_csv(R / "dropout_draws.csv")
r["err"], r["hit"], r["width"] = r.est - r.truth, (r.lo <= r.truth) & (r.truth <= r.hi), r.hi - r.lo
agg = dict(sets=("err", "size"), bias=("err", "mean"), rmse=("err", lambda x: np.sqrt((x ** 2).mean())), cov=("hit", "mean"), width=("width", "mean"), ind=("pehe", "mean"), const=("pehe_const", "mean"))
t, s = r.groupby(["n", "method"]).agg(**agg), r.groupby(["n", "scenario", "method"]).agg(**agg)
M = [("naive", "Unadjusted", "Un"), ("OLS", "Regression", "Reg"), ("causal forest", "Causal forest", "For"), ("CausalPFN", "CausalPFN, default", "Pfn"),
     ("CausalPFN calibrated", "CausalPFN, calibrated", "Cal"), ("CausalPFN all in view", "CausalPFN, all lifters", "All")]
v = {"Reps": int(r.groupby(["n", "scenario", "method"]).size().max()), "AllSets": big(t.loc[(8000, "CausalPFN all in view")].sets)}
L = []
for n in (2000, 8000):
    first = True
    for m, lab, mm in M:
        if (n, m) not in t.index: continue
        q = t.loc[(n, m)]; L.append(" & ".join([big(n) if first else "", lab, num(q.bias, 2), num(q.rmse, 2), f"{100 * q['cov']:.0f}", num(q.width, 2)]) + r" \\"); first = False
        k = ("Two" if n == 2000 else "Eight") + mm; v[k + "Bias"], v[k + "Rmse"], v[k + "Cov"], v[k + "Width"] = num(q.bias, 2), num(q.rmse, 2), f"{100 * q['cov']:.0f}", num(q.width, 2)
    L.append(r"\addlinespace")
(T / "average.tex").write_text("\n".join(L[:-1]) + END)
L = []
for n in (2000, 8000):
    for i, (sc, lab, ss) in enumerate((("no effect", "No effect", "None"), ("uniform -3", "Same for all", "Same"), ("older lose more", "Older lose more", "Old"))):
        row = [big(n) if i == 0 else "", lab, num(s.loc[(n, sc, "OLS")].const, 2)]
        for m, _, mm in (M[2], M[3], M[5]):
            x = num(s.loc[(n, sc, m)].ind, 2) if (n, sc, m) in s.index else "--"
            row.append(x); v[("Two" if n == 2000 else "Eight") + ss + mm] = x
        v[("Two" if n == 2000 else "Eight") + ss + "Const"] = row[2]
        L.append(" & ".join(row) + r" \\")
    L.append(r"\addlinespace")
(T / "individual.tex").write_text("\n".join(L[:-1]) + END)
L = []
for k, lab, kk in (("annual adjusted drift", "Change per cohort year, 2014--2017", "Drift"), ("2017 adjusted placebo", "2017 as a made-up break year, trend removed", "Placebo"),
                   ("2017 vs 2014 OLS", "2017 against 2014, regression, trend kept", "Gap"), ("2017 vs 2014 causal forest", "2017 against 2014, causal forest, trend kept", "GapFor")):
    q = c.loc[k]; L.append(f"{lab} & {num(q.estimate, 2)} & {num(q.lo, 2)} to {num(q.hi, 2)}" + r" \\"); v[kk], v[kk + "Ci"] = num(q.estimate, 2), f"{num(q.lo, 2)} to {num(q.hi, 2)}"
(T / "checks.tex").write_text("\n".join(L) + END)
v |= {"Eligible": big(d.eligible.sum()), "Returned": big(d.returned.sum()), "Pool": big(d.first_returning_cohort.sum()), "ReturnRate": f"{100 * d.returned.sum() / d.eligible.sum():.0f}",
      "DropNaive": num(o.naive.mean(), 1), "DropLo": num(o.lo.mean(), 1), "DropHi": num(o.hi.mean(), 1), "DropIn": f"{100 * o.covered.mean():.0f}", "DropDraws": len(o)}
w = pd.read_csv(R / "confirm_test.csv"); w["err"], w["hit"], w["half"] = w.estimate - w.truth, (w.lo <= w.truth) & (w.truth <= w.hi), (w.hi - w.lo) / 2
main, reg, h2 = (w[w.quantity.str.startswith(k)] for k in ("MAIN", "regression", "H2"))
z = main[main.scenario == "no effect"]
v |= {"PlanSets": len(main), "PlanBias": num(main.groupby("scenario").err.mean().abs().max(), 2), "PlanCov": f"{100 * main.hit.mean():.0f}", "PlanHalf": num(main.half.mean(), 1),
      "PlanRegOldCov": f"{100 * reg[reg.scenario == 'older lose more'].hit.mean():.0f}", "PlanRegOldBias": num(reg[reg.scenario == "older lose more"].err.mean(), 1),
      "PlanAgeCov": f"{100 * h2.hit.mean():.0f}", "PlanAgeHalf": num(h2.half.mean(), 1), "PlanDetOne": f"{100 * (z.hi - 1 < 0).mean():.0f}", "PlanDetTwo": f"{100 * (z.hi - 2 < 0).mean():.0f}",
      "PlanMeanThree": f"{100 * (z.hi - 3 < -2).mean():.0f}", "PlanMeanFour": f"{100 * (z.hi - 4 < -2).mean():.0f}", "PlanNone": f"{100 * ((z.lo > -2) & (z.hi < 2)).mean():.0f}"}
for y, k in ((2016, "Six"), (2017, "Seven")):
    q = pd.read_csv(R / f"confirm_placebo_{y}.csv").set_index("quantity")
    for n, m in (("MAIN causal forest, trend corrected", "Main"), ("causal forest, no trend correction", "Raw")):
        v[f"Pl{k}{m}"], v[f"Pl{k}{m}Ci"] = num(q.loc[n].estimate, 2), f"{num(q.loc[n].lo, 2)} to {num(q.loc[n].hi, 2)}"
save_numbers(v)
