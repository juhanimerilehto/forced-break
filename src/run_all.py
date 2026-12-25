"""Rebuilds every result and figure. Stop at any time; the same command continues.

    python src/run_all.py data/openpowerlifting_2026-12-19.parquet --quick     (test: 1 repetition at 2,000 lifters, results in results_quick)
    python src/run_all.py data/openpowerlifting_2026-12-19.parquet             (full run, needs an NVIDIA GPU; results in results_new)
"""
import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
data = a.data.resolve()
out = SRC.parent / ("results_quick" if a.quick else "results_new")
out.mkdir(exist_ok=True)


def run(script, *args):
    print(f"\n== {script}", flush=True)
    code = subprocess.run([sys.executable, str(SRC / script), *map(str, args)]).returncode
    if code:
        raise SystemExit(f"{script} stopped (code {code}); see the message above.")


pre = data.parent / "pre2020.parquet"
if not pre.exists():
    run("prepare.py", data, pre)
run("checks_table.py", pre, out)
small = ["--reps", 1, "--n", 2000] if a.quick else []
run("simulate.py", pre, out / "simulation_results.csv", *small)
run("all_in_view_fast.py", pre, out / "all_in_view_results.csv", *small)
run("figure.py", out, out / "forced_break.png")
print(f"\nDone. Results are in {out}")
