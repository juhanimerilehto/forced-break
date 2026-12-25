"""Semi-synthetic simulation. Uses pre-2020 cohorts only: real covariates and real outcomes,
a made-up exposure and a known, injected effect.

    python simulate.py pre2020.parquet simulation_results.csv
    python simulate.py pre2020.parquet test.csv --reps 1 --n 2000 --device cpu     (quick test)

CPU workers build the datasets and fit the standard methods; one process feeds CausalPFN to the GPU.
Results are saved after every dataset. Stop with Ctrl+C at any time and run the same command to continue.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker: the workers themselves fill the CPU
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import argparse
import csv
import itertools
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import pandas as pd

from fb_common import COVARIATES, PFN, forest, naive, ols

SCENARIOS = ("no effect", "uniform -3", "older lose more")
FIELDS = ["n", "rep", "scenario", "method", "truth", "est", "lo", "hi", "pehe", "pehe_const"]
_D = None


def true_effect(name, age):
    if name == "no effect":
        return np.zeros(len(age))
    if name == "uniform -3":
        return np.full(len(age), -3.0)
    return np.where(age < 23, -1.0, np.where(age < 35, -3.0, -6.0))


def load(path):
    global _D
    d = pd.read_parquet(path)
    _D = d[d.returned].drop_duplicates("id").reset_index(drop=True)


def rows_for(task, res, cate, tau):
    n, rep, si = task
    out = []
    for m, (e, lo, hi) in res.items():
        out.append(dict(n=n, rep=rep, scenario=SCENARIOS[si], method=m, truth=tau.mean(), est=e, lo=lo, hi=hi,
                        pehe=np.nan if cate is None else np.sqrt(np.mean((cate - tau) ** 2)),
                        pehe_const=np.sqrt(np.mean((e - tau) ** 2))))
    return out


def standard_methods(task):
    """Runs in a CPU worker."""
    n, rep, si = task
    d, rng = _D, np.random.default_rng([2020, rep, si])
    s = d.iloc[rng.choice(len(d), n, replace=False)]
    X, y0 = s[COVARIATES].to_numpy(float), s.chg.to_numpy()
    z = lambda c: ((s[c] - d[c].mean()) / d[c].std()).to_numpy()
    # exposure depends on experience, recent form and age, all of which also predict the outcome
    p = 1 / (1 + np.exp(-(0.6 * z("exp_y") + 0.4 * z("age_i") - 0.4 * z("since_prev"))))
    t = (rng.random(n) < p).astype(float)
    tau = true_effect(SCENARIOS[si], s.age_i.to_numpy())
    y = y0 + t * tau
    rows = rows_for(task, {"naive": naive(X, t, y), "OLS": ols(X, t, y)}, None, tau)
    e, cate = forest(X, t, y, seed=rep, n_jobs=1)
    rows += rows_for(task, {"causal forest": e}, cate, tau)
    return task, rows, X, t, y, tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pre"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--n", type=int, nargs="+", default=[2000, 8000])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()

    import torch
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"No GPU visible to PyTorch {torch.__version__}. Update the NVIDIA driver and check that "
                         "environment.yml installed a +cu build, or add --device cpu (much slower).")
    if a.device == "cpu":
        torch.set_num_threads(os.cpu_count() or 1)
    print("CausalPFN on", torch.cuda.get_device_name(0) if a.device == "cuda" else "CPU", "|", a.workers, "CPU workers")

    tasks = [(n, r, s) for n, r, s in itertools.product(sorted(a.n), range(a.reps), range(len(SCENARIOS)))]
    done = set()
    if os.path.exists(a.out):
        old = pd.read_csv(a.out)
        old = old[old.groupby(["n", "rep", "scenario"]).method.transform("size") == 5]  # drop a half-written dataset
        old.to_csv(a.out, index=False)
        done = {(int(n), int(r), SCENARIOS.index(s)) for n, r, s in zip(old.n, old.rep, old.scenario)}
    todo = [t for t in tasks if t not in done]
    print(len(done & set(tasks)), "datasets already done,", len(todo), "to go", flush=True)
    if not todo:
        return

    model = PFN(a.device)
    new = not os.path.exists(a.out)
    start, k, queue = time.time(), 0, iter(todo)
    with open(a.out, "a", newline="") as f, \
            ProcessPoolExecutor(a.workers, initializer=load, initargs=(a.pre,)) as pool:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        running = {pool.submit(standard_methods, t) for t in itertools.islice(queue, 2 * a.workers)}
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                task, rows, X, t, y, tau = fut.result()
                res, cate = model(X, t, y, seed=task[1], calibrate=True)
                w.writerows(rows + rows_for(task, res, cate, tau))
                f.flush()
                k += 1
                for nxt in itertools.islice(queue, 1):
                    running.add(pool.submit(standard_methods, nxt))
                if k <= 3 or k % 25 == 0 or k == len(todo):
                    m = (time.time() - start) / 60
                    print(f"{k}/{len(todo)} datasets, {m:.1f} min, now at n={task[0]}", flush=True)


if __name__ == "__main__":
    main()
