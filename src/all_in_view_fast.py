"""The same analysis as all_in_view.py, with the work reductions of speed.py (sorting on the GPU, no repeated neighbour search, no unused
per-lifter quantiles). It first computes three datasets both ways and stops if any number differs by more than 1e-4 points.

    python all_in_view_fast.py pre2020.parquet all_in_view_results.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import simulate as sim


def one(model, n, rep, si):
    task, _, X, t, y, tau = sim.standard_methods((n, rep, si))
    res, cate = model(X, t, y, seed=rep)
    return [r | {"method": "CausalPFN all in view"} for r in sim.rows_for(task, res, cate, tau)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pre"); ap.add_argument("out"); ap.add_argument("--reps", type=int, default=500); ap.add_argument("--n", type=int, default=8000)
    a = ap.parse_args()
    sim.load(a.pre)
    sim.forest = lambda *x, **k: ((np.nan,) * 3, None)
    model = sim.PFN("cuda")
    model.est.max_context_length = model.est.num_neighbours = 1 << 15
    slow = [one(model, a.n, 0, si)[0] for si in range(3)]              # as shipped, before the speed-ups are switched on
    import speed
    speed.activate(model)
    fast = [one(model, a.n, 0, si)[0] for si in range(3)]
    worst = max(abs(x[c] - y[c]) for x, y in zip(slow, fast) for c in ("truth", "est", "lo", "hi", "pehe"))
    print(f"largest difference between the two versions: {worst:.2g}", flush=True)
    if worst > 1e-4:
        raise SystemExit("Not equivalent, nothing was saved.")
    rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []
    done, start = {(r["rep"], r["scenario"]) for r in rows}, time.time()
    for rep in range(a.reps):
        for si, name in enumerate(sim.SCENARIOS):
            if (rep, name) not in done:
                rows += one(model, a.n, rep, si)
                pd.DataFrame(rows).to_csv(a.out + ".part", index=False); os.replace(a.out + ".part", a.out)
        if rep % 10 == 9:
            print(rep + 1, f"{(time.time() - start) / 60:.1f} min", flush=True)
