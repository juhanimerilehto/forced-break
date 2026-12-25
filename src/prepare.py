"""Build the pre-2020 cohort table. The 2020 cohort is deliberately left out until the plan is registered.

    python prepare.py openpowerlifting_2026-12-19.parquet pre2020.parquet
"""
import sys

import pandas as pd

from fb_common import cohort, connect

con = connect(sys.argv[1])
pd.concat([cohort(con, y) for y in (2014, 2015, 2016, 2017)], ignore_index=True).to_parquet(sys.argv[2])
