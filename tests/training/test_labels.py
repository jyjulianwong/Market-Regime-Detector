import numpy as np
import pandas as pd

from market_regime_detector.training.labels import (
    build_fred_label_set,
    build_stock_indices_label_set,
    growth_label,
    growth_label_stock_indices,
    inflation_label,
    inflation_label_stock_indices,
    recession_label,
)


def _monthly_series(start: str, values: list[float]) -> pd.Series:
    """FRED convention: one observation dated the 1st of each reference month."""
    dates = pd.date_range(start, periods=len(values), freq="MS")
    return pd.Series(values, index=dates)


def test_growth_label_above_and_below_trend() -> None:
    cfnai_ma3 = _monthly_series("2020-01-01", [0.5, -0.2, 0.0, 0.3])

    label = growth_label(cfnai_ma3)

    expected_index = pd.to_datetime(["2020-01-31", "2020-02-29", "2020-03-31", "2020-04-30"])
    pd.testing.assert_index_equal(label.index, pd.DatetimeIndex(expected_index))
    # 0.5 > 0 -> up; -0.2 <= 0 -> down; 0.0 is not > 0 -> down; 0.3 > 0 -> up.
    np.testing.assert_array_equal(label.to_numpy(), [1.0, 0.0, 0.0, 1.0])


def test_recession_label_is_the_complement_of_usrec() -> None:
    usrec = _monthly_series("2020-01-01", [0.0, 1.0, 1.0, 0.0])

    label = recession_label(usrec)

    np.testing.assert_array_equal(label.to_numpy(), [1.0, 0.0, 0.0, 1.0])


def test_growth_label_reindexes_month_start_dates_onto_month_ends() -> None:
    """FRED series are dated the 1st; the label index must match the feature
    matrices' real calendar month-end convention (`freq="ME"`), not the raw
    month-start dates coming out of the lake."""
    cfnai_ma3 = _monthly_series("2024-02-01", [0.1])

    label = growth_label(cfnai_ma3)

    assert label.index[0] == pd.Timestamp("2024-02-29")


def test_inflation_label_detects_accelerating_inflation() -> None:
    """16 months of CPI: a flat 1%/month rate for the first 12 (Jan23-Dec23), then
    stepping up to 2%/month for the last 4 (Jan24-Apr24). By the final month
    (Apr24), 3-month-annualized inflation should clearly exceed the trailing
    year-over-year rate measured 3 months earlier — hand-computed below,
    independently of `training/labels.py`'s own formula.
    """
    base = [100.0 * (1.01**i) for i in range(12)]
    accelerated = [base[-1] * (1.02**i) for i in range(1, 5)]
    cpiaucsl = _monthly_series("2023-01-01", base + accelerated)

    label = inflation_label(cpiaucsl)

    # infl_3m_ann at Apr24 = (cpiaucsl[Apr24]/cpiaucsl[Jan24])**4 - 1 = (1.02**3)**4 - 1
    expected_3m_ann = (1.02**3) ** 4 - 1
    # infl_yoy_lagged at Apr24 = cpiaucsl.pct_change(12) measured at Jan24 = cpiaucsl[Jan24]/cpiaucsl[Jan23] - 1
    expected_yoy_lagged = (base[-1] * 1.02) / base[0] - 1
    assert expected_3m_ann > expected_yoy_lagged  # sanity check on the hand-computation itself

    assert label.loc[pd.Timestamp("2024-04-30")] == 1.0


def test_inflation_label_is_nan_before_enough_history_exists() -> None:
    """Fewer than 16 months of data means `infl_yoy_lagged` is undefined for every
    month — must come back as `NaN`, never silently `False` (pandas' `>` would
    otherwise treat the comparison as "not accelerating," which misrepresents
    "unknown" as a real answer)."""
    cpiaucsl = _monthly_series("2023-01-01", [100.0 * (1.01**i) for i in range(10)])

    label = inflation_label(cpiaucsl)

    assert label.isna().all()


def test_build_fred_label_set_stores_lag_without_shifting_the_series() -> None:
    """`label_lag_months` is metadata the scoring harness applies later — building
    a `FredLabelSet` must not itself shift any series, whatever lag is passed."""
    cfnai_ma3 = _monthly_series("2020-01-01", [0.5, -0.2])
    usrec = _monthly_series("2020-01-01", [0.0, 1.0])
    cpiaucsl = _monthly_series("2020-01-01", [100.0, 101.0])

    default_lag = build_fred_label_set(cfnai_ma3, usrec, cpiaucsl)
    custom_lag = build_fred_label_set(cfnai_ma3, usrec, cpiaucsl, label_lag_months=3)

    assert default_lag.label_lag_months == 1
    assert custom_lag.label_lag_months == 3
    pd.testing.assert_series_equal(default_lag.growth, custom_lag.growth)
    pd.testing.assert_series_equal(default_lag.growth_recession, custom_lag.growth_recession)
    pd.testing.assert_series_equal(default_lag.inflation, custom_lag.inflation)


def _price_series(start: str, base_price: float, monthly_pct_changes: list[float]) -> pd.Series:
    """Builds a monthly, month-start-dated price level series by compounding
    `monthly_pct_changes` onto `base_price` — the raw-price shape
    `_asset_monthly_return` expects (mirrors `_monthly_series` above, which
    builds already-a-rate FRED series instead).
    """
    prices = [base_price]
    for pct in monthly_pct_changes:
        prices.append(prices[-1] * (1 + pct))
    dates = pd.date_range(start, periods=len(prices), freq="MS")
    return pd.Series(prices, index=dates)


def _warm_up_pct_changes(n: int, seed: int = 0) -> list[float]:
    """Small-amplitude noise, just large enough to give every asset's expanding
    std a real (non-zero) value so `_signed_composite_label`'s z-score is
    defined — `MIN_OBSERVATIONS=24` months of this precede the single decisive
    month each test below actually cares about.
    """
    rng = np.random.default_rng(seed)
    result: list[float] = rng.normal(loc=0.0, scale=0.01, size=n).tolist()
    return result


def test_growth_label_stock_indices_is_up_when_equities_and_credit_outperform_bonds() -> None:
    """24 months of quiet noise (warm-up for the expanding z-score), then one
    month where equities/credit jump sharply positive and treasuries jump
    sharply negative — unambiguously "risk-on," so the sign-weighted composite
    must be positive and the label `1.0`.
    """
    warm_up = _warm_up_pct_changes(24)
    equities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    credit = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    treasuries = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])

    label = growth_label_stock_indices(equities, treasuries, credit)

    assert label.iloc[-1] == 1.0


def test_growth_label_stock_indices_is_down_when_bonds_outperform_equities_and_credit() -> None:
    """The mirror image of the above: equities/credit sell off, treasuries
    rally — the flight-to-safety signal, so the label must be `0.0`."""
    warm_up = _warm_up_pct_changes(24)
    equities = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])
    credit = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])
    treasuries = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])

    label = growth_label_stock_indices(equities, treasuries, credit)

    assert label.iloc[-1] == 0.0


def test_inflation_label_stock_indices_is_up_when_gold_and_commodities_outperform_bonds() -> None:
    warm_up = _warm_up_pct_changes(24)
    gold = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    commodities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    treasuries = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])

    label = inflation_label_stock_indices(gold, commodities, treasuries)

    assert label.iloc[-1] == 1.0


def test_inflation_label_stock_indices_is_down_when_bonds_outperform_gold_and_commodities() -> None:
    warm_up = _warm_up_pct_changes(24)
    gold = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])
    commodities = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])
    treasuries = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])

    label = inflation_label_stock_indices(gold, commodities, treasuries)

    assert label.iloc[-1] == 0.0


def test_build_stock_indices_label_set_defaults_to_no_label_lag() -> None:
    """Unlike `FredLabelSet` (`label_lag_months=1`, CFNAI/CPI publish a month
    behind), market closes are same-day knowledge — no publication lag to
    apply, for either the `_current` or `_lagging` version."""
    warm_up = _warm_up_pct_changes(24)
    equities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    treasuries = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])
    gold = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    commodities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    credit = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])

    label_set = build_stock_indices_label_set(equities, treasuries, gold, commodities, credit)

    assert label_set.label_lag_months == 0
    assert label_set.growth_current.iloc[-1] == 1.0
    assert label_set.inflation_current.iloc[-1] == 1.0


def test_build_stock_indices_label_set_lagging_defaults_to_three_months() -> None:
    warm_up = _warm_up_pct_changes(24)
    equities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    treasuries = _price_series("2020-01-01", 100.0, [*warm_up, -0.20])
    gold = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    commodities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])
    credit = _price_series("2020-01-01", 100.0, [*warm_up, 0.20])

    label_set = build_stock_indices_label_set(equities, treasuries, gold, commodities, credit)

    assert label_set.leading_indicator_lag_months == 3


def test_stock_indices_lagging_labels_are_the_current_ones_re_dated_three_months_later() -> None:
    """`_lagging` must carry the exact same values as `_current`, just moved
    `leading_indicator_lag_months` months later on the calendar — re-dating,
    not recomputing. Use a custom lag so the test doesn't coincidentally pass
    at the library default.
    """
    warm_up = _warm_up_pct_changes(24)
    equities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20, -0.05])
    treasuries = _price_series("2020-01-01", 100.0, [*warm_up, -0.20, 0.05])
    gold = _price_series("2020-01-01", 100.0, [*warm_up, 0.20, -0.05])
    commodities = _price_series("2020-01-01", 100.0, [*warm_up, 0.20, -0.05])
    credit = _price_series("2020-01-01", 100.0, [*warm_up, 0.20, -0.05])

    label_set = build_stock_indices_label_set(
        equities, treasuries, gold, commodities, credit, leading_indicator_lag_months=2
    )

    assert label_set.leading_indicator_lag_months == 2
    expected_index = pd.DatetimeIndex(label_set.growth_current.index) + pd.offsets.MonthEnd(2)
    pd.testing.assert_index_equal(
        pd.DatetimeIndex(label_set.growth_lagging.index), pd.DatetimeIndex(expected_index)
    )
    np.testing.assert_array_equal(
        label_set.growth_lagging.to_numpy(), label_set.growth_current.to_numpy()
    )
    np.testing.assert_array_equal(
        label_set.inflation_lagging.to_numpy(), label_set.inflation_current.to_numpy()
    )
