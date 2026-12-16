"""Self-check for adaptive_truncation_mapping. Run: python tests/test_adaptive_truncation.py"""

import polars as pl

from lifecaster.preprocessing import adaptive_truncation_mapping


def test_groups_most_specific_first():
    codes = ["DI252"] * 10 + ["DI251"] * 2 + ["DI250"] * 2 + ["DI21"] + ["XA"] * 3
    mapping = adaptive_truncation_mapping(
        pl.Series(codes), threshold=5, levels=[3, 4, 5], prefix="D"
    )
    assert (
        mapping
        == {
            "DI252": "DI252",  # frequent enough on its own
            "DI251": "DI2",  # DI25 leftovers (4) miss the threshold, DI2 leftovers (5) reach it
            "DI250": "DI2",
            "DI21": "DI2",
            "XA": "XA",  # outside the prefix filter
        }
    ), mapping


def test_rare_codes_map_to_themselves():
    mapping = adaptive_truncation_mapping(
        pl.Series(["DI252", "DK"]), threshold=5, levels=[3, 4, 5]
    )
    assert mapping == {"DI252": "DI252", "DK": "DK"}, mapping


if __name__ == "__main__":
    test_groups_most_specific_first()
    test_rare_codes_map_to_themselves()
    print("ok")
