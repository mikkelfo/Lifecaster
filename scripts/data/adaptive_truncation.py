"""Adds a `<col>_adaptrunc` column (see adaptive_truncation_mapping) to the dumps of the sources
below, in place. Run before prep_structured.py, which tokenizes the `_adaptrunc` columns."""

import polars as pl

from lifecaster.paths import FPATH
from lifecaster.preprocessing import adaptive_truncation_mapping

THRESHOLD = 100
# (code column, prefix lengths, sources that share one mapping)
SPECS = [
    ("aktionsdiagnose", [4, 5, 6, 7, 8, 9], ["lpr"]),
    ("speciale", [2, 6], ["sygesik"]),
    (
        "ger7",
        [1, 2, 4, 7],
        [
            "decisions",
            "charges",
            "conferred_charges",
            "minor_charges",
            "victims",
            "jail_parole_start",
        ],
    ),
]

for col, levels, names in SPECS:
    paths = [FPATH.DUMP_DIR / f"{name}.parquet" for name in names]
    code = pl.col(col).cast(pl.Utf8)
    codes = pl.concat([pl.scan_parquet(p).select(code) for p in paths]).collect()[col]
    mapping = adaptive_truncation_mapping(codes, THRESHOLD, levels)
    for p in (
        paths
    ):  # rewrite in place via a temp file; reruns recompute from the raw column
        tmp = p.with_suffix(".tmp")
        pl.scan_parquet(p).with_columns(
            code.replace_strict(mapping).alias(f"{col}_adaptrunc")
        ).sink_parquet(tmp)
        tmp.replace(p)
    print(f"{col}: {len(mapping)} codes -> {len(set(mapping.values()))} tokens")
