"""Smoke tests: DataLoader handles data/raw/round-1/ as a drop-in.

Verifies the three-day Round 1 layout loads without error, both new products
(ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT) are present, empty-book rows do not
leak 0.0 mid values into fair values, anonymized trades are preserved, and
the absent observations CSV results in empty Observation objects.

This is verification-only — if a test fails due to a loader bug, file a
separate change before patching the loader.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.core.loader import DataLoader

ROUND1_DIR = "data/raw/round-1"
PRODUCTS = {"ASH_COATED_OSMIUM", "INTARIAN_PEPPER_ROOT"}


@pytest.fixture(scope="module")
def loader() -> DataLoader:
    return DataLoader(ROUND1_DIR)


@pytest.fixture(scope="module")
def day_minus_2(loader: DataLoader):
    return loader.load(1, -2)


@pytest.fixture(scope="module")
def day_minus_1(loader: DataLoader):
    return loader.load(1, -1)


@pytest.fixture(scope="module")
def day_0(loader: DataLoader):
    return loader.load(1, 0)


def test_available_returns_three_days(loader: DataLoader) -> None:
    assert loader.available() == [(1, -2), (1, -1), (1, 0)]


@pytest.mark.parametrize("day", [-2, -1, 0])
def test_load_all_three_days_has_10k_entries(loader: DataLoader, day: int) -> None:
    data = loader.load(1, day)
    assert len(data) == 10000
    assert data[0].state.timestamp == 0
    assert data[-1].state.timestamp == 999900


@pytest.mark.parametrize("day_fixture", ["day_minus_2", "day_minus_1", "day_0"])
def test_both_products_present_every_timestep(request, day_fixture: str) -> None:
    data = request.getfixturevalue(day_fixture)
    for td in data:
        assert PRODUCTS.issubset(td.state.order_depths.keys()), (
            f"ts={td.state.timestamp} missing product(s); "
            f"got {set(td.state.order_depths.keys())}"
        )


@pytest.mark.parametrize("day", [-2, -1, 0])
def test_empty_book_rows_do_not_leak_zero_mid_into_fair_values(
    loader: DataLoader, day: int
) -> None:
    """Identify timesteps where a product's source row is all-NaN bid/ask,
    then confirm the loader did NOT emit a FairValue with mid == 0.0 there."""
    prices_df = pd.read_csv(f"{ROUND1_DIR}/prices_round_1_day_{day}.csv", sep=";")
    bid_cols = [f"bid_price_{i}" for i in (1, 2, 3)]
    ask_cols = [f"ask_price_{i}" for i in (1, 2, 3)]
    empty_mask = prices_df[bid_cols + ask_cols].isna().all(axis=1)
    empty_rows = prices_df[empty_mask]
    assert len(empty_rows) > 0, (
        f"Expected at least one empty-book row on day {day} to exercise this test"
    )

    data = loader.load(1, day)
    data_by_ts = {td.state.timestamp: td for td in data}

    for _, row in empty_rows.iterrows():
        ts = int(row["timestamp"])
        product = str(row["product"])
        td = data_by_ts[ts]
        fv = td.fair_values.get(product)
        # Either the FV wasn't produced at all, or it explicitly has no mid
        # (None), or its mid is a real non-zero value. A spurious 0.0 mid
        # from an empty book is what we're guarding against.
        if fv is not None and fv.mid is not None:
            assert fv.mid != 0.0, (
                f"Empty-book row at ts={ts} product={product} leaked "
                f"mid=0.0 into fair_values (should be None)"
            )


def test_anonymized_trades_preserved(loader: DataLoader) -> None:
    """Round 1 historical trades have blank buyer/seller columns. The loader
    must preserve them as empty strings (not the literal 'nan' string that
    pd.read_csv would produce if NaN handling is wrong)."""
    any_blank_pair = False
    bad_nan_string = False
    for day in (-2, -1, 0):
        data = loader.load(1, day)
        for td in data:
            for trades in td.state.market_trades.values():
                for t in trades:
                    if t.buyer == "" and t.seller == "":
                        any_blank_pair = True
                    if t.buyer == "nan" or t.seller == "nan":
                        bad_nan_string = True
    assert any_blank_pair, "Expected at least one fully-anonymized trade"
    assert not bad_nan_string, "Found 'nan' string in counterparty — NaN handling is wrong"


@pytest.mark.parametrize("day", [-2, -1, 0])
def test_load_df_masks_empty_book_mid_to_nan(loader: DataLoader, day: int) -> None:
    """Regression: IMC writes mid_price=0 for empty-book rows. load_df()
    must replace those with NaN so the dashboard shows a gap rather than a
    spurious dive to zero."""
    prices_df, _ = loader.load_df(1, day)
    bid_cols = [f"bid_price_{i}" for i in (1, 2, 3)]
    ask_cols = [f"ask_price_{i}" for i in (1, 2, 3)]
    empty_book = prices_df[bid_cols + ask_cols].isna().all(axis=1)
    assert empty_book.any(), f"day {day} has no empty-book rows to exercise this test"
    empty_mids = prices_df.loc[empty_book, "mid_price"]
    assert empty_mids.isna().all(), (
        f"day {day}: {(~empty_mids.isna()).sum()} empty-book rows still have "
        f"non-NaN mid_price (sample: {empty_mids[~empty_mids.isna()].head().tolist()})"
    )
    # And: no row anywhere should have mid_price == 0 (real mids are well above 0).
    assert (prices_df["mid_price"] == 0).sum() == 0, "mid_price==0 leaked through the mask"


@pytest.mark.parametrize("day_fixture", ["day_minus_2", "day_minus_1", "day_0"])
def test_observations_are_empty(request, day_fixture: str) -> None:
    """Round 1 ships no observations CSV; all Observation objects must be
    empty defaults."""
    data = request.getfixturevalue(day_fixture)
    for td in data:
        obs = td.state.observations
        assert obs.plainValueObservations == {}
        assert obs.conversionObservations == {}
