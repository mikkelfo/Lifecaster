"""One outcome cohort (first heart attack), built like those in scripts/data/outcomes.py"""

import polars as pl
from outcomes_common import DATA, fullpop, get_cohort, get_positives

lpr = pl.read_parquet(DATA / "lpr.parquet")
positives = get_positives(lpr, "aktionsdiagnose_adaptrunc", ["HEA_ICD10_DI21"])
cohort = get_cohort(positives, fullpop)
(DATA / "outcomes").mkdir()
cohort.select("person_id", "censor", "outcome", "predict").write_parquet(
    DATA / "outcomes" / "demo.parquet"
)
