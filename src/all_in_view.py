"""CausalPFN with every lifter in view, on the same simulated datasets as simulate.py.

    python all_in_view.py private/pre2020.parquet output/all_in_view_results.csv
    python all_in_view.py private/pre2020.parquet test.csv --reps 1

By default the package reads at most 1,024 lifters per group near each query, picked by a rough effect estimated from the
same data. With 2,000 lifters that is nearly everyone; with 8,000 it is not. Here both limits are lifted. Nothing else
changes: same datasets, seeds, weights and interval. Saved after every dataset; the same command continues a stopped run.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import simulate as sim


def no_forest(*args, **kw):
    return (np.nan,) * 3, None  # the forest results already exist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pre"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--n", type=int, nargs="+", default=[8000])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    sim.load(a.pre)
    sim.forest = no_forest
    model = sim.PFN(a.device)
    model.est.max_context_length = model.est.num_neighbours = 1 << 15
    rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []
    done, start = {(r["n"], r["rep"], r["scenario"]) for r in rows}, time.time()
    for n in a.n:
        for rep in range(a.reps):
            for si, name in enumerate(sim.SCENARIOS):
                if (n, rep, name) in done:
                    continue
                task, _, X, t, y, tau = sim.standard_methods((n, rep, si))
                res, cate = model(X, t, y, seed=rep)
                rows += [r | {"method": "CausalPFN all in view"} for r in sim.rows_for(task, res, cate, tau)]
                pd.DataFrame(rows).to_csv(a.out, index=False)
            print(n, rep + 1, f"{(time.time() - start) / 60:.1f} min", flush=True)
