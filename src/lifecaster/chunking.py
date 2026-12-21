"""Functions responsible for creating in-memory chunks of big parquet files"""

from typing import List, Union

import polars as pl
import pyarrow.compute as pc
import pyarrow.dataset as ds
from tqdm import tqdm

from lifecaster.utils import get_pnrs


def yield_chunks(sources: Union[ds.Dataset, List[ds.Dataset]], chunk_size=20_000):
    """Yields chunks (pl.DataFrame) from sources (ds.Dataset)"""
    pnrs = get_pnrs(sources)

    for i in tqdm(range(0, len(pnrs), chunk_size), "Creating Dataset"):
        chunk_pnrs = pnrs[i : i + chunk_size]
        if isinstance(sources, ds.Dataset):
            yield get_chunk(sources, chunk_pnrs)
        elif isinstance(sources, list):
            yield [get_chunk(source, chunk_pnrs) for source in sources]
        else:
            raise ValueError(
                f"Wrong typing {type(sources)}, only ds.Dataset or List[ds.Dataset]"
            )


def get_chunk(source: ds.Dataset, chunk_pnrs: List) -> pl.DataFrame:
    """Subsets source into a table using chunk_pnrs and converts to pl.DataFrame"""
    table = source.to_table(filter=pc.is_in(pc.field("person_id"), chunk_pnrs))
    return pl.from_arrow(table)
