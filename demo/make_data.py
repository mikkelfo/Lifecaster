"""Synthetic register dumps for 4,000 made-up people. Everything is random except one
pattern: a diabetes code (DE110) often comes 2-8 years before a heart attack (DI210)."""

import ast
from pathlib import Path

import numpy as np
import polars as pl

from lifecaster.paths import FPATH

N = 4000
YEAR = 365.25 * 24 * 3600  # seconds
rng = np.random.default_rng(0)


def seconds(year):
    return (np.asarray(year) - 1970) * YEAR


def dates(sec):
    return pl.Series((np.asarray(sec) * 1e6).astype(np.int64)).cast(pl.Datetime("us"))


# The sources and columns come from dataset_configs in prep_structured.py
script = Path(__file__).parents[1] / "scripts" / "data" / "prep_structured.py"
ns = {}
for node in ast.parse(script.read_text()).body:
    if isinstance(node, ast.Assign) and (
        isinstance(node.value, ast.Constant)
        or ast.unparse(node.targets[0]) == "dataset_configs"
    ):
        exec(compile(ast.Module([node], []), str(script), "exec"), ns)

# Population, observation periods and the 70/10/20 split
COHORT = FPATH.DATA / "lifecaster_data" / "cohort"
COHORT.mkdir(parents=True)
FPATH.DUMP_DIR.mkdir(parents=True)
person_id = np.arange(N)
birth, end = seconds(rng.uniform(1950, 1980, N)), seconds(2024)
pop = pl.DataFrame({"person_id": person_id, "birthday": dates(birth).dt.truncate("1d")})
pop.write_parquet(COHORT.parent / "full_pop_w_birthday.parquet")
pop.write_parquet(COHORT / "fullpop.parquet")
pop.select(
    "person_id",
    event_start_date="birthday",
    event_final_date=pl.lit(dates([end])[0]),
).write_parquet(COHORT / "periods.parquet")
splits = np.split(rng.permutation(N), [int(0.7 * N), int(0.8 * N)])
for name, ids in zip(["train", "val", "test"], splits):
    pl.DataFrame({"person_id": ids}).write_parquet(COHORT / f"{name}.parquet")

# The pattern: 30% have a heart attack; 85% of them had diabetes first, 10% of the rest
attack = rng.random(N) < 0.3
attack_date = seconds(rng.uniform(2010, 2024, N))
diabetes = rng.random(N) < np.where(attack, 0.85, 0.10)
diabetes_date = attack_date - rng.uniform(2, 8, N) * YEAR

# Code columns that adaptive_truncation.py reads, with their number of digits
CODES = {"aktionsdiagnose": ("DK", 3), "speciale": ("", 6), "ger7": ("", 7)}

for name, config in ns["dataset_configs"].items():
    date_col = config["date_col_name"]
    if name == "background":
        df = pop.rename({"birthday": date_col})
    else:
        ids = np.repeat(person_id, rng.poisson(1, N))
        sec = rng.uniform(np.maximum(birth[ids], seconds(1980)), end)
        df = pl.DataFrame({"person_id": ids, date_col: dates(sec)})
    for col, spec in config["columns"].items():
        raw = col.removesuffix("_adaptrunc")
        if "overall_bin" in spec or "yearly_bin" in spec:
            values = rng.lognormal(10, 1, len(df))
        elif raw in CODES:
            prefix, digits = CODES[raw]
            pool = [
                f"{prefix}{c}" for c in rng.integers(10 ** (digits - 1), 10**digits, 20)
            ]
            values = rng.choice(pool, len(df))
        else:
            values = rng.integers(1, 10, len(df)).astype(str)
        df = df.with_columns(pl.Series(raw, values))
    if name == "lpr":
        planted = [
            pl.DataFrame(
                {"person_id": person_id[who], date_col: dates(when[who])}
            ).with_columns(aktionsdiagnose=pl.lit(code))
            for who, when, code in [
                (diabetes, diabetes_date, "DE110"),
                (attack, attack_date, "DI210"),
            ]
        ]
        df = pl.concat([df, *planted], how="diagonal")
    df.write_parquet(FPATH.DUMP_DIR / f"{name}.parquet")
