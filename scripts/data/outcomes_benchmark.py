"""Builds the cohorts for the established-model benchmarks (Figure 2), in
lifecaster_data/outcomes_benchmark/, read by paper/established_models.py.

Unlike outcomes.py, these mimic the cohort of the paper each model comes from:
- Death: the HEA_lifelines_Death cohort from outcomes.py
- log_earnings: Mincer wage regression, log-earnings as a regression target
- cvd2014: SCORE2, first CVD event after 2014-01-01 for 40-69 year olds
- NVAF_stroke: CHA2DS2-VASc, stroke after a first atrial fibrillation diagnosis
- fertility: conception (birth minus 9 months), women may be positive repeatedly
- oxrec: OxRec, violent reoffending after release from prison

Run after outcomes.py."""

import os

os.environ["POLARS_MAX_THREADS"] = "8"
os.environ["RAYON_NUM_THREADS"] = "8"

import polars as pl
from outcomes_common import (
    DATA,
    GUILTY,
    add_predict,
    fullpop,
    get_cohort,
    get_positives,
    kept_birthyears,
)

from lifecaster.paths import FPATH
from lifecaster.utils import calc_ages

BENCHMARK = DATA / "outcomes_benchmark"  # read by paper/established_models.py
BENCHMARK.mkdir(exist_ok=True)

# Death

death = pl.read_parquet(DATA / "outcomes" / "HEA_lifelines_Death.parquet")
death.write_parquet(BENCHMARK / "Death.parquet")

# Wage regression -- Mincer: 100k person-years per year, log-earnings as target

ind = pl.read_parquet(
    FPATH.DUMP_DIR / "income.parquet",
    columns=["person_id", "referencetid", "perindkialt_13"],
).rename({"referencetid": "date_col", "perindkialt_13": "income"})
positives = (
    ind.filter((pl.col("date_col") >= pl.date(2010, 1, 1)) & (pl.col("income") > 0))
    .join(fullpop.select("person_id", "birthday"), on="person_id")
    .with_columns(
        birthyear=pl.col("birthday").dt.year(),
        outcome=pl.col("income").log(),
        censor="date_col",
    )
)

samples = []
for year in range(2010, 2024):
    year_pos = positives.filter(pl.col("date_col").dt.year() == year)
    if len(year_pos) == 0:
        break
    year_pos = year_pos.join(kept_birthyears(year_pos), on="birthyear", how="semi")
    samples.append(year_pos.sort("person_id", "date_col").sample(n=100_000, seed=42))
cohort = add_predict(pl.concat(samples))

# Regression target: the log-earnings, once per PREDICT token (see lifecaster.regression)
cohort = cohort.select(
    "person_id",
    "censor",
    "predict",
    target=pl.col("outcome").repeat_by(pl.col("predict").list.len()),
    outcome=pl.lit(None, dtype=pl.Datetime("us")),  # no event date
)
cohort.write_parquet(BENCHMARK / "log_earnings.parquet")

# CVD -- SCORE2 (Supplementary Table 5): 40-69 year olds without prior CVD or
# diabetes on 2014-01-01, first fatal or non-fatal CVD event after

lpr = (
    pl.read_parquet(
        FPATH.DUMP_DIR / "lpr.parquet",
        columns=["person_id", "dato_start", "aktionsdiagnose"],
    )
    .rename({"dato_start": "date_col"})
    .filter(pl.col("date_col") <= pl.date(2024, 1, 1))
)
aarsag = pl.read_parquet(FPATH.DUMP_DIR / "causes_of_death.parquet")

# fmt: off
NONFATAL = [
    "I21", "I22", "I23", "I61", "I63", "I64", "I65", "I66", "I670", "I672", "I673",
    "I674", "I676", "I677", "I678", "I679", "I680", "I681", "I688", "I69",
]
FATAL = [
    "I10", "I11", "I12", "I13", "I14", "I15", "I16", "I20", "I21", "I22", "I23", "I24",
    "I25", "I46", "I47", "I48", "I49", "I50", "I510", "I511", "I512", "I513", "I515",
    "I516", "I517", "I518", "I519", "I52", "I61", "I63", "I64", "I65", "I66", "I670",
    "I672", "I673", "I674", "I676", "I677", "I678", "I679", "I680", "I681", "I688",
    "I69", "I70", "I71", "I72", "I73", "R960", "R961",
]
PRIOR = [
    "E10", "E11", "E12", "E13", "E14", "I20", "I21", "I22", "I23", "I24", "I25", "I60",
    "I61", "I62", "I63", "I64", "G45", "I65", "I66", "I70", "I71", "I72", "I73", "I74",
]
# fmt: on
nonfatal = get_positives(
    # From the index date on, so an earlier event can't hide a later one
    lpr.filter(pl.col("date_col") >= pl.date(2014, 1, 1)),
    "aktionsdiagnose",
    [f"D{code}" for code in NONFATAL],
)
fatal = get_positives(aarsag, "aarsag", FATAL)

fatal = fatal.drop("aarsag").with_columns(pl.col("date_col").dt.cast_time_unit("us"))
positives = get_positives(pl.concat((nonfatal.drop("aktionsdiagnose"), fatal)))

prior = get_positives(lpr, "aktionsdiagnose", [f"D{code}" for code in PRIOR]).filter(
    pl.col("date_col") < pl.date(2014, 1, 1)
)

cvd2014 = (
    fullpop.with_columns(
        index_date=pl.date(2014, 1, 1),
    )
    .with_columns(age=calc_ages("index_date"))
    .filter((40 <= pl.col("age")) & (pl.col("age") < 70))
    .filter(
        (pl.col("event_start_date") <= pl.col("index_date"))
        & (pl.col("event_final_date") >= pl.col("index_date"))
    )
    .join(prior, on="person_id", how="anti")
    .drop("birthday", "event_start_date", "event_final_date", "age")
    .cast({"index_date": pl.Datetime("us")})
    .sort("index_date")
    .join_asof(
        positives.sort("date_col"),
        by="person_id",
        left_on="index_date",
        right_on="date_col",
        strategy="forward",
    )
    .select(
        "person_id",
        predict=pl.concat_list(pl.col("index_date")),
        censor="index_date",
        outcome="date_col",
    )
)

cvd2014.write_parquet(BENCHMARK / "cvd2014.parquet")

# Stroke & thromboembolism -- CHA2DS2-VASc
# Cohort as in Olesen et al. 2011 (BMJ 342:d124), without secondary diagnoses or
# procedure codes (valve surgery): follow-up starts 7 days after the first AF diagnosis

lpr = pl.read_parquet(
    DATA / "lpr.parquet",
    columns=["person_id", "date_col", "aktionsdiagnose_adaptrunc"],
)
aarsag = pl.read_parquet(FPATH.DUMP_DIR / "causes_of_death.parquet")
lmdb = pl.read_parquet(
    DATA / "lmdb.parquet",
    columns=["person_id", "date_col", "atc"],
).with_columns(pl.col("date_col").cast(pl.Datetime("us")))
deaths = (
    pl.read_parquet(
        DATA / "cohort" / "lifelines.parquet",
        columns=["person_id", "event_final_date", "event_cause_final"],
    )
    .filter(pl.col("event_cause_final") == "Doed")
    .select("person_id", date_col=pl.col("event_final_date").cast(pl.Datetime("us")))
)


def diagnosed(codes):
    return lpr.filter(
        pl.any_horizontal(
            pl.col("aktionsdiagnose_adaptrunc").str.starts_with(f"HEA_ICD10_D{code}")
            for code in codes
        )
    ).select("person_id", "date_col")


NVAF = get_positives(lpr, "aktionsdiagnose_adaptrunc", ["HEA_ICD10_DI48"]).select(
    "person_id", af="date_col"
)
start = pl.col("af").dt.offset_by("7d")

# Every stroke / thromboembolism, fatal or not
codes = ["I26", "I63", "I64", "I74"]
fatal = aarsag.filter(
    pl.any_horizontal(pl.col("aarsag").str.starts_with(code) for code in codes)
).select("person_id", pl.col("date_col").dt.cast_time_unit("us"))
positives = pl.concat((diagnosed(codes), fatal)).sort("date_col")

anticoagulants = lmdb.filter(
    pl.col("atc").str.starts_with("HEA_atc_B01AA")  # vitamin K antagonists
    | pl.col("atc").str.starts_with("HEA_atc_B01AB")  # heparins
)
excluded = pl.concat(
    [
        # Valve disease before AF
        NVAF.join(diagnosed(["I05", "I06", "I34", "I35"]), on="person_id").filter(
            pl.col("date_col") <= pl.col("af")
        ),
        # Anticoagulants from 180 days before to the start of follow-up
        NVAF.join(
            anticoagulants.select("person_id", "date_col"), on="person_id"
        ).filter(
            pl.col("date_col").is_between(pl.col("af").dt.offset_by("-180d"), start)
        ),
        # Stroke or death before the start of follow-up
        NVAF.join(pl.concat((positives, deaths)), on="person_id").filter(
            pl.col("date_col").is_between(pl.col("af"), start)
        ),
    ]
).select("person_id")

cohort = (
    NVAF.join(excluded, on="person_id", how="anti")
    .select("person_id", censor=start)
    .sort("censor")
    .join_asof(
        positives,
        by="person_id",
        left_on="censor",
        right_on="date_col",
        strategy="forward",
        allow_exact_matches=False,
    )
    .select("person_id", "censor", predict=pl.concat_list("censor"), outcome="date_col")
)

cohort = cohort.filter(pl.col("censor") >= pl.date(2010, 1, 1))
cohort.write_parquet(BENCHMARK / "NVAF_stroke.parquet")

# Fertility

sex = pl.read_parquet(
    DATA / "background.parquet",
    columns=["person_id", "female"],
).filter(pl.col("female") == "DEM_female_1")

women = fullpop.join(sex, on="person_id", how="semi")

family_births_deaths = pl.read_parquet(DATA / "family_births_deaths.parquet").filter(
    pl.col("event").str.contains("Birth") & (pl.col("relation") == "DEM_relation_Child")
)

positives = (
    family_births_deaths.join(sex, on="person_id", how="semi")
    .with_columns(pl.col("date_col").dt.offset_by("-9mo"))
    .select("person_id", "date_col")
    .unique()
)

# A woman can be positive again in a later year (one row per conception)
cohort = get_cohort(positives, women, repeats=True)
cohort.write_parquet(BENCHMARK / "fertility.parquet")

# Violent reoffense

jail = (
    pl.read_parquet(FPATH.DUMP_DIR / "sentences.parquet")
    .cast({"ind_ger7": pl.Int64})
    .cast({"ind_ger7": pl.String})
    .filter(
        (pl.col("ind_fgslkod") == 5)
        & ((pl.col("ind_overfkod") != "X") | pl.col("ind_overfkod").is_null())
    )
    .filter(pl.col("ind_loesldto") >= pl.date(2010, 1, 1))
    .select(
        "person_id",
        censor=pl.col("ind_loesldto"),
        predict=pl.concat_list(pl.col("ind_loesldto")),
    )
    .unique()
)

violent = (
    pl.read_parquet(DATA / "decisions.parquet")
    .filter(
        pl.any_horizontal(
            pl.col("ger7_adaptrunc").str.starts_with(f"SOC_ger7_{code}")
            for code in ["11", "12", "1312", "1380"]
        )
        & pl.col("afgtypko").is_in(GUILTY)
    )
    .filter(pl.col("date_col") >= pl.date(2010, 1, 1))
    .select("person_id", "date_col")
)

violent_reoffense = (
    jail.sort("censor")
    .join_asof(
        violent.sort("date_col"),
        left_on="censor",
        right_on="date_col",
        by="person_id",
        strategy="forward",
    )
    .rename({"date_col": "outcome"})
)

violent_reoffense.write_parquet(BENCHMARK / "oxrec.parquet")
