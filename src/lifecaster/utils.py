from collections import Counter

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from lightning.pytorch.utilities import rank_zero_only

rprint = rank_zero_only(print)  # print on rank 0 only


def get_pnrs(sources: ds.Dataset | list[ds.Dataset]) -> pa.Array:
    """Gets unique pnrs from Dataset or list of Dataset"""
    if isinstance(sources, ds.Dataset):
        return pc.unique(sources.to_table(columns=["person_id"])["person_id"])
    if isinstance(sources, list):
        return pc.unique(
            pa.concat_arrays(
                pc.unique(source.to_table(columns=["person_id"])["person_id"])
                for source in sources
            )
        )
    else:
        raise TypeError(
            f"{type(sources)} is not supported, only ds.Dataset and list[ds.Dataset]"
        )


def get_background_length(background: pl.DataFrame):
    """Returns number of background cols (not accounting person_id and date)"""
    bg_cols = set(background.columns)
    return len(bg_cols - set(["person_id", "date_col"]))


def calculate_abspos(
    date_col: pl.Expr, origin_point=pl.datetime(2020, 1, 1, time_unit="ns")
):
    """Calculate absolute position (abspos) given datetime col and origin_point (default 1/1/2020)"""
    return (date_col - origin_point).dt.total_seconds() / 60 / 60  # hours


def calc_ages(date_col):
    """Age in whole years at date_col (needs a `birthday` column), named age"""
    return (
        pl.when(
            (pl.col("birthday").dt.month() > pl.col(date_col).dt.month())
            | (
                (pl.col("birthday").dt.month() == pl.col(date_col).dt.month())
                & (pl.col("birthday").dt.day() > pl.col(date_col).dt.day())
            )
        )
        .then((pl.col(date_col).dt.year() - pl.col("birthday").dt.year()) - 1)
        .otherwise((pl.col(date_col).dt.year() - pl.col("birthday").dt.year()))
        .alias("age")
    )


def create_weights(outcomes: list[int], op=lambda x: x, pprint=True) -> list[float]:
    """
    Creates weights for a outcome list to be used in a WeightedRandomSampler.

    Args:
        outcomes (list[int]): A list of integer outcomes.
        op (Optional: Callable): An optional operation to apply to the denominator of the weights
    Returns:
        list: A list of weights for each outcome.
    """
    # Count the frequency of each outcome
    counter = Counter(outcomes)

    # Calculate weight for each class with optional operation
    weights = {key: 1 / op(count) for key, count in counter.items()}
    if not create_weights.done:
        rprint("Sampling with weights: ", weights)
        create_weights.done = True

    # Assign weights to each element in the outcomes list
    sample_weights = [weights[outcome] for outcome in outcomes]

    return sample_weights


# Sets the `done` status to False so print only happens once
create_weights.done = False
