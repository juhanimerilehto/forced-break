# Before the forced break

**Which method should we trust to measure what the 2020 lockdowns did to strength, and can we find out before looking at the answer?**

![CausalPFN is accurate on average, but too sure of itself, and its default setting hurts with more data](paper/figures/forced_break.png)

We take real powerlifting records from 2014 to 2017, invent a break, add a known effect, and check which methods find it. This is a methods study. It says nothing yet about the real effect of 2020.

The report is in [`paper/forced-break.pdf`](paper/forced-break.pdf).

> **Exploratory stage.** No strength result from after the break has been looked at, and none will be until the analysis plan is registered. For the 2020 lifters we have seen only who was eligible, who competed again and when, and their characteristics before the break.

## Findings so far

- Regression and causal forests recover the average effect, and their 95% intervals hold the truth in 93 to 95% of datasets.
- CausalPFN, a foundation model for causal effects, is about as accurate, but its intervals hold the truth in only 85% (2,000 lifters) and 78% (8,000 lifters). The package's own calibration makes this worse.
- CausalPFN's estimates for individuals get worse with more data. The cause is a default limit on how many lifters the model reads. Without the limit, it is the best method tested for individual effects, but its intervals stay too narrow.

- The complete analysis planned for 2020 recovers a known effect in 300 made-up cohorts of the real size. Its 95% interval holds the truth in 98% of them.

## Reproduce

```powershell
conda env create -f environment.yml
conda activate forced-break
python src/run_all.py data/openpowerlifting_2026-12-19.parquet --quick
python src/run_all.py data/openpowerlifting_2026-12-19.parquet
```

`--quick` runs one repetition with 2,000 lifters as a test. The full run needs an NVIDIA GPU with 12 GB and takes hours; stop it at any time and the same command continues. New results go to `results_new`, so the deposited ones stay untouched. CausalPFN downloads its weights from Hugging Face on first use. See [`data/README.md`](data/README.md) for the data.

The planned analysis runs on years without a break as a test. It refuses to build the 2020 cohort without the link of the published plan, [`PREREGISTRATION.md`](PREREGISTRATION.md):

```powershell
python src/confirm.py data/openpowerlifting_2026-12-19.parquet --placebo 2017 --out results_new
```

To rebuild the report's tables and numbers from the deposited results, no data or GPU needed:

```powershell
python tools/make_tables.py
cd paper
latexmk -pdf forced-break.tex
```

## Contents

| Path | What it holds |
|---|---|
| `PREREGISTRATION.md` | The analysis plan, fixed before the locked data are opened |
| `src/fb_common.py` | Cohorts, characteristics and estimators |
| `src/prepare.py` | Builds the 2014 to 2017 cohorts; never touches 2020 |
| `src/checks.py`, `src/checks_table.py` | Trend between cohorts and selective return |
| `src/simulate.py`, `src/summarise.py` | Known-effect simulation |
| `src/all_in_view.py` | CausalPFN with the reading limit lifted |
| `src/all_in_view_fast.py`, `src/speed.py` | The same, with repeated work skipped; checks itself against the package first |
| `src/confirm.py` | The analysis planned for 2020, locked until registration |
| `src/confirm_test.py` | Known-answer test of the planned analysis |
| `src/figure.py` | The figure |
| `src/run_all.py` | Runs everything in order |
| `results/` | Result files behind every estimate in the report |
| `tools/make_tables.py` | Writes the report's tables and quoted estimates from `results/` |
| `paper/` | LaTeX source, bibliography and PDF |
| `data/README.md` | How to get the data |

## Citing and licence

See `CITATION.cff`. Code is under the MIT licence. The report, figure and result tables are under CC BY 4.0.
