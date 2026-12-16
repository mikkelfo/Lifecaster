"""Adds a `<col>_adaptrunc` column (see adaptive_truncation_mapping) to the dumps that
scripts/prep_structured.py reads as `*_adaptrunc.parquet`. Run before prep_structured.py."""

import polars as pl

from lifecaster.paths import FPATH
from lifecaster.preprocessing import adaptive_truncation_mapping

THRESHOLD = 100
# (code column, prefix lengths, dumps that share one mapping)
SPECS = [
    ("aktionsdiagnose", [4, 5, 6, 7, 8, 9], ["lpr_combined_DUMP_augmented"]),
    ("speciale", [2, 6], ["sygesikring_combined_DUMP_AUGMENTED"]),
    (
        "ger7",
        [1, 2, 4, 7],
        [
            "kraf_fse_DUMP_AUGMENTED",
            "krsi_fse_DUMP_AUGMENTED",
            "krko_fse_DUMP_AUGMENTED",
            "krms_DUMP_AUGMENTED",
            "krof_fse_DUMP_AUGMENTED",
            "fse_jail_parole_start",
        ],
    ),
]

for col, levels, names in SPECS:
    paths = [FPATH.DUMP_DIR / f"{name}.parquet" for name in names]
    code = pl.col(col).cast(pl.Utf8)
    codes = pl.concat([pl.scan_parquet(p).select(code) for p in paths]).collect()[col]
    mapping = adaptive_truncation_mapping(codes, THRESHOLD, levels)
    for p in paths:
        pl.scan_parquet(p).with_columns(
            code.replace_strict(mapping).alias(f"{col}_adaptrunc")
        ).sink_parquet(p.with_name(f"{p.stem}_adaptrunc.parquet"))
    print(f"{col}: {len(mapping)} codes -> {len(set(mapping.values()))} tokens")
