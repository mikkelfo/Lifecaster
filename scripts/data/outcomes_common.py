"""Shared setup for outcomes.py and outcomes_benchmark.py: population, splits and
the cohort-building helpers."""

import numpy as np
import polars as pl

from lifecaster.paths import FPATH
from lifecaster.utils import calc_ages

DATA = FPATH.DATA / "lifecaster_data"  # source_dir in configs/

fullpop = pl.read_parquet(DATA / "cohort" / "fullpop.parquet")
periods = pl.read_parquet(DATA / "cohort" / "periods.parquet")
train = pl.read_parquet(DATA / "cohort" / "train.parquet")
val = pl.read_parquet(DATA / "cohort" / "val.parquet")
test = pl.read_parquet(DATA / "cohort" / "test.parquet")

fullpop = fullpop.join(
    periods.sort("event_final_date").group_by("person_id").last(),
    on="person_id",
    how="inner",
)

# Decision types (afgtypko) with a guilty verdict: sentences, fines, measures and
# bans; not acquittals, dropped charges or warnings (see Statistics Denmark's
# AFG_AFGTYPKO documentation)
# fmt: off
GUILTY = [
    f"SOC_afgtypko_{i}"
    for i in [1, 2, 3, 4, 5, 6, 8, 12, 13, 15, 19, 20, 21, 81, 82, 83, 84, 86, 88, 14, 18,
              70, 80, 60, 89, 90]
]
# fmt: on


def get_positives(df, column=None, codes=None):
    """First event per person, among rows where `column` starts with one of `codes`"""
    if column is not None and codes is not None:
        df = df.filter(
            pl.any_horizontal(pl.col(column).str.starts_with(c) for c in codes)
        )
    return df.sort("date_col").group_by("person_id").first()


def kept_birthyears(year_pos, cut=5):
    """Birthyears left after cutting the cut% earliest and latest born positives"""
    cut = int(year_pos.height * (cut / 100))
    valids = year_pos.sort("birthday")[
        cut : year_pos.height - cut
    ]  # [cut:-cut] is empty when cut=0
    return valids.select("birthyear").unique()


def get_year_pop(positives, pop, year, repeats=False):
    positives = positives.join(
        pop.select("person_id", "birthday"), on="person_id"
    ).with_columns(birthyear=pl.col("birthday").dt.year())
    year_pos = positives.filter(pl.col("date_col").dt.year() == year)
    if len(year_pos) == 0:
        return None

    # CDF filter on birthyear
    birthyears = kept_birthyears(year_pos)
    year_pos_cdf = year_pos.join(birthyears, on="birthyear", how="semi")

    # Invalid: cut by the CDF filter, or (without repeats) an earlier event
    invalid_pos = year_pos.join(year_pos_cdf, on="person_id", how="anti")
    if not repeats:
        prev_pos = positives.filter(pl.col("date_col") < pl.date(year, 1, 1))
        invalid_pos = pl.concat((prev_pos, invalid_pos))

    # Observed this year, valid and within the kept birthyears
    final_year_pop = (
        pop.filter(
            (pl.col("event_final_date") >= pl.date(year, 1, 1))
            & (pl.col("event_start_date") < pl.date(year + 1, 1, 1))
        )
        .with_columns(birthyear=pl.col("birthday").dt.year())
        .join(invalid_pos, on="person_id", how="anti")
        .join(birthyears, on="birthyear", how="semi")
        .join(year_pos_cdf, on="person_id", how="left")
        .select("person_id", "birthday", "birthyear", outcome="date_col")
    )
    print(
        f"{f'{year} positives:':<20} {len(year_pos_cdf):_} (total {len(final_year_pop):_}) ({year_pos_cdf['birthyear'].min()}-{year_pos_cdf['birthyear'].max()})"
    )
    return final_year_pop


def k_sampling(df, k, seed=42):
    # Split groups, sorted so the seeded draws don't depend on row order
    treated = df.filter(pl.col("outcome").is_not_null()).sort("person_id")
    controls = df.filter(pl.col("outcome").is_null()).sort("person_id")

    controls_idx = controls.with_columns(idx=pl.int_range(pl.len()).over("birthyear"))

    # Draws k controls per treated within birthyears
    for i in range(150):
        rng = np.random.default_rng(seed)

        expanded = (
            treated.join(controls.group_by("birthyear").len(), on="birthyear")
            .sort("person_id")
            .select(pl.all().repeat_by(k + i).explode())
        )

        idx = rng.integers(0, expanded["len"].to_numpy())
        matched = (
            expanded.with_columns(idx=pl.Series(idx), draw=pl.int_range(pl.len()))
            .drop("len")
            .join(controls_idx, on=["birthyear", "idx"])
            .drop("idx", "birthyear")
        )

        matched = (
            matched.join(periods, left_on="person_id_right", right_on="person_id")
            .filter(
                # Ensure they are observed at the outcome time
                (pl.col("outcome") >= pl.col("event_start_date"))
                & (pl.col("outcome") <= pl.col("event_final_date"))
            )
            .drop("event_start_date", "event_final_date")
            .sort("draw")
        )

        counts = matched.group_by("person_id").len()["len"]
        if len(counts) == len(treated) and all(counts >= k):
            # Take the first k
            matched = matched.group_by("person_id", maintain_order=True).head(k)
            break
    else:
        print(len(counts), len(treated))
        print(counts)
        raise ValueError("No matches found")

    sample = pl.concat(
        (
            matched.select(
                "person_id", "birthday", "outcome", censor="outcome"
            ).unique(),  # POSITIVES
            matched.select(
                person_id="person_id_right",
                birthday="birthday",
                outcome=pl.lit(None),
                censor="outcome",
            ),  # NEGATIVES
        )
    )
    assert len(sample) == len(treated) * (k + 1), (len(sample), len(treated) * (k + 1))
    return sample


def add_predict(cohort):
    """PREDICT dates 10, 5, 3 and 1 years before censor (after birth), and summary"""
    cohort = cohort.with_columns(
        birthyear=pl.col("birthday").dt.year(),
        age=calc_ages("censor"),
        predict=pl.concat_list(
            pl.when(pl.col("censor").dt.offset_by(offset) > pl.col("birthday"))
            .then(pl.col("censor").dt.offset_by(offset))
            .otherwise(None)
            for offset in ["-10y", "-5y", "-3y", "-1y"]
        ).list.drop_nulls(),
    ).filter(pl.col("predict").list.len() > 0)

    def counts(df):
        return f"{len(df):_} ({df['outcome'].is_not_null().sum():_})"

    print(f"{'Final cohort:':<20} {counts(cohort)}")
    print(
        f"{'Birthdates:':<20} {cohort['birthyear'].min()}-{cohort['birthyear'].max()}"
    )
    print(f"{'Ages:':<20} {cohort['age'].min()}-{cohort['age'].max()}")
    splits = [counts(cohort.join(s, on="person_id")) for s in [train, val, test]]
    print(f"{'Train/val/test:':<20} " + "  /  ".join(splits))
    return cohort


def get_cohort(positives, pop, repeats=False):
    """One positive per year with an event (1:1 matched control), 2010-2023.
    repeats=True lets a person be positive again in a later year (fertility)."""
    print(f"{'Full positives:':<20} {len(positives):_}")
    samples = []
    for year in range(2010, 2024):
        final_year_pop = get_year_pop(positives, pop, year, repeats)
        if final_year_pop is None:
            continue
        if repeats:  # several events in one year: keep the first
            final_year_pop = (
                final_year_pop.sort("outcome").group_by("person_id").first()
            )
        samples.append(k_sampling(final_year_pop, 1))
    return add_predict(pl.concat(samples))
