# Preregistration: The forced break: did the 2020 competition break leave powerlifters weaker?

Version 1.0. This plan was written before the locked data were opened. The date that counts is the date of the public release that contains this file, as recorded by Zenodo. Later changes appear as new versions, with the reason stated, and never replace this one.

## Metadata

### Description

Lockdowns in spring 2020 closed gyms and stopped powerlifting meets. We use public competition records to estimate whether regular raw powerlifters were weaker 18 to 36 months later than earlier cohorts predict, and whether older lifters lost more. The analysis, its code and its decision rules were fixed and tested on years without a break and on made-up data with a known effect.

### Contributors

Juhani Merilehto; Samuli Oja

### License

CC-BY 4.0

### Subject

Kinesiology; Sports Sciences; Applied Statistics

### Tags

powerlifting; strength; COVID-19; detraining; causal inference; open data

## Study information

### Research questions

1.  Did the 2020 competition break leave regular raw powerlifters weaker 18 to 36 months later?

2.  Was the loss larger in older than in younger lifters?

3.  Does a pretrained causal model (CausalPFN) agree with a causal forest on the average effect?

### Hypotheses

- H1 (directional): the change in competition total is lower in the 2020 cohort than the placebo cohorts and their trend predict.

- H2 (directional): the change is more negative in lifters aged 35 or over than in those under 23.

- H3 (method, not a test of the break): CausalPFN’s average effect falls within the causal forest’s 95% interval.

## Data description

### Datasets used

OpenPowerlifting, export of 19 December 2026 (revision ff7206c5; 4,100,791 entries). We use full meets (squat, bench press and deadlift) in raw equipment with a valid total and body weight, for lifters recorded as men or women.

### Data availability

Publicly available

### Data access

No restrictions. The maintainers place the data in the public domain. The download link always gives the newest export, so the file used is identified by checksum: SHA-256 of the CSV 6e85342577b39ab55f0bf732592428185a59d7d67d00b6f481795c2232d42259.

### Data identifiers

<https://www.openpowerlifting.org>

### Access date

December 2026 (export dated 19 December 2026)

### Data collection procedures

Volunteers collect published meet results from federations worldwide. Coverage varies by country, federation and year. The sample is competitive lifters who entered meets regularly, not the public. In the placebo cohorts, 70% of the records are from men and 38% have their last meet in the USA.

### Data collection procedures documentation

<https://gitlab.com/openpowerlifting/opl-data>

### Codebook

<https://openpowerlifting.gitlab.io/opl-csv/bulk-csv-docs.html>. Fields used: Name, Sex, Event, Equipment, Age, BodyweightKg, TotalKg, Date, MeetCountry.

## Variables

### Manipulated variables

Not applicable. This is an observational study.

### Measured variables

- **Outcome:** 100 × the natural log of (first total 18 to 36 months after the index date ÷ last total before it).

- **Exposure:** 2020 cohort (index date 15 March 2020) against the placebo cohorts of 2014, 2015, 2016 and 2017.

- **Covariates:** sex, age, whether age is missing, body weight, log of the last two totals, years since first meet, number of meets, days between the last two meets, and whether the last meet was in the USA. All are measured before the index date.

- **Age bands for H2:** under 23, 23 to 34, 35 or over.

### Missing data

Age is missing in 14% of placebo records. It is set to 26 and flagged. Lifters without an age are left out of H2. Lifters who do not compete in the window have no outcome: 57.4% to 59.6% per cohort, as already counted. They enter only the dropout bounds.

### Unit of analysis

One record per lifter and cohort. A lifter is eligible with a last meet in the six months before 15 March and at least two meets in the two years before it. Expected sample: about 8,740 returning lifters of 21,643 eligible in 2020, and 13,473 returning records of 31,850 in the placebo cohorts, from 9,243 lifters.

### Statistical outliers

The outcome is limited to ±40. In the placebo cohorts this changes 291 of 13,473 records. No record is removed.

### Sampling weights

None exist and none are used.

## Knowledge of data

### Prior publication or dissemination

None published. The authors have drafted technical reports on results from before 15 March 2020 in the same archive: this plan’s method test, dropout, weight classes, round-number attempts, and missed squats.

### Prior knowledge

Both authors have access to all results from cohorts up to 2017, including the yearly trend and the placebo tests. For the 2020 cohort, it is known who was eligible, who competed again and when, and the lifters’ characteristics before the break: 40.4% returned, against 41.9% to 42.6% in the placebo cohorts. No total lifted after 15 March 2020 has been summarised or compared. The analysis script refuses to build the 2020 cohort without the link of this registration.

## Analyses

### Statistical models

**Trend.** Ordinary regression of the outcome on cohort year, the covariates, and squares of those that are not yes/no, in the placebo cohorts. The yearly change moves every placebo outcome to 2020.

**H1.** Causal forest with double machine learning (econml 0.17.1, CausalForestDML): 500 trees; random forests of 200 trees with at least 20 records per leaf for the outcome and cohort models; two-fold cross-fitting that never splits a lifter; seed 0. The estimate is the average effect among the 2020 lifters. Its variance is the forest’s plus the trend’s, multiplied by the squared distance in years from the average placebo cohort to 2020.

**H2.** Ordinary regression with separate 2020 effects for the three age bands, band terms, cohort trend, covariates and squares. The test is the effect at 35 or over minus the effect under 23, with errors clustered by lifter.

**H3.** CausalPFN 0.1.5 with the reading limit raised so that it uses every lifter. The average over the 2020 lifters is compared with the H1 interval.

### Effect size

The smallest effect of interest is 2 points, about 2% of a total (10 kg on 500 kg). The conclusion is repeated with limits of 1 and 3 points.

### Statistical power

The complete script was run on 300 made-up 2020 cohorts of the expected size. The main interval has a half-width of 0.9 points.

- **H1:** a true loss of 1 point is told apart from zero in 52% of datasets, 1.5 points in 92%, and 2 points in 100%.

- **Meaningful loss (interval wholly below −2):** declared in 52% of datasets if the true loss is 3 points and in 100% if it is 4.

- **No meaningful loss:** declared in 99% if there is no effect.

- **H2:** a true difference of 1 point between the age bands is detected in 80% of datasets, and 2 points in 99%.

### Inference criteria

Two-sided 95% intervals. H1 is supported if the main interval lies wholly below 0, and the loss is called meaningful only if it lies wholly below −2. If it lies wholly between −2 and +2, the paper reports no meaningful lasting loss. H2 is supported if its interval lies wholly below 0. H1 is the only primary test, so no correction for multiple tests is made; H2 is secondary and H3 descriptive.

### Assumption violation or model non-convergence

If the causal forest cannot be computed, the trend-corrected regression becomes the main estimate, and the paper says so and notes that it is less reliable when losses vary with age. If CausalPFN cannot read every lifter on the hardware available, H3 is reported as not tested. If the 2020 cohort differs from the counts above, the reason is reported. Any other departure from the code is listed in the paper with its reason.

### Reliability and robustness testing

- **Known-answer test, done:** over the 300 made-up cohorts, the main estimate was off by at most 0.05 points on average, and its interval held the truth in 98%. The H2 interval held it in 95%.

- **Placebo years, done:** treated as break years, 2017 gives +0.35 points (−0.50 to 1.21) and 2016 gives +0.75 (−0.30 to 1.79).

- **Without the trend correction:** both placebo estimates are positive, so the earlier decline may have been slowing down. The causal forest is therefore also reported without the correction. If the two versions lead to different conclusions, the paper calls the result sensitive to the trend.

- **Dropout:** trimming (Lee) bounds are reported beside the main estimate.

- **Regression:** trend-corrected regression is reported as a check. In the test it was off by 0.5 points when older lifters lost more.

- **Threshold:** the conclusion is repeated with limits of 1 and 3 points.

### Exploratory analysis

Effects by sex, by country group and by date of return, and CausalPFN’s effects by age band, may be shown. They are labelled exploratory and support no main conclusion.
