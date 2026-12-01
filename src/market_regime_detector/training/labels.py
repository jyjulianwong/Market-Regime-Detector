from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FredLabelSet:
    """Ground truth for scoring only, derived from official FRED macro releases
    — never fed to a model as a feature (that would be circular, since these use
    final revised data, not point-in-time knowledge). `label_lag_months` records
    how many months behind a decision month-end `t` these series are actually
    knowable by (CFNAI/CPI for month `t` publish in `t+1`); applying that lag is
    the scoring harness's job (`training/benchmarks.py`/`training/harness.py`),
    not this module's — these are the raw, un-shifted label series.

    One of two ground-truth sources `training/harness.run_evaluation` scores
    every model against (see `StockIndicesLabelSet` below) — "did the economy
    actually grow/inflate," as distinct from "did markets subsequently behave as
    if it did."
    """

    growth: pd.Series
    growth_recession: pd.Series
    inflation: pd.Series
    label_lag_months: int = 1


@dataclass(frozen=True)
class StockIndicesLabelSet:
    """Ground truth for scoring only, derived from asset-class monthly returns
    rather than FRED macro data — the Bridgewater All Weather quadrant mapping
    (growth: equities and credit outperforming is "risk-on," government bonds
    rallying is the flight-to-safety signal; inflation: gold and commodities
    outperforming is the inflation-up signal, government bonds again the
    inflation-down signal), combined into one 0.0/1.0 label per axis the same
    sign-weighted-composite way `training/baseline.py`'s `baseline_signal`
    combines FRED feature composites — see `growth_label_stock_indices`/
    `inflation_label_stock_indices` below for the exact sign table.

    No `label_lag_months` publication lag the way CFNAI/CPI have — a market
    close is same-day knowledge, the same reasoning `publication_lag_days=0`
    uses for daily market features in `common/feature_config.py` — and no
    `growth_recession` analogue, since NBER recessions have no market-return
    equivalent; this type simply omits the field rather than carrying one that
    would always be meaningless.
    """

    growth: pd.Series
    inflation: pd.Series
    label_lag_months: int = 0


def _to_month_end(series: pd.Series) -> pd.Series:
    """Reindexes a FRED series (conventionally dated the 1st of its reference
    month) onto real calendar month-ends, matching the feature matrices' index
    convention (`freq="ME"`, brief section 4.2/`training/dataset.py`).
    `.resample("ME").last()` is exact here, not an approximation — each of these
    series has exactly one observation per month, so "last" just relabels it.
    """
    return series.sort_index().resample("ME").last().dropna()


def growth_label(cfnai_ma3: pd.Series) -> pd.Series:
    """1.0 if the Chicago Fed National Activity Index's 3-month average is positive
    ("above-trend growth"), else 0.0. The primary growth label — pre-registered
    (brief section on evaluation): fixed before looking at any score, never
    revised to improve one.
    """
    monthly = _to_month_end(cfnai_ma3)
    return (monthly > 0).astype(float)


def recession_label(usrec: pd.Series) -> pd.Series:
    """`growth_up = 1 - USREC`. A secondary growth label — NBER recessions are rare
    events over this project's sample (brief section on evaluation notes ~2 in the
    scored window), so this is a sanity check against `growth_label`, never a
    second target to tune against.
    """
    monthly = _to_month_end(usrec)
    return (1.0 - monthly).astype(float)


def inflation_label(cpiaucsl: pd.Series) -> pd.Series:
    """1.0 if 3-month-annualized CPI inflation exceeds its own trailing year-over-
    year rate as of 3 months ago ("inflation accelerating relative to its recent
    trend"), else 0.0. The primary inflation label — pre-registered, same
    discipline as `growth_label`.

    Both `infl_3m_ann` and `infl_yoy_lagged` must exist for a month to get a label;
    `pandas`' `>` comparison silently evaluates to `False` when either side is
    `NaN`, which would misrepresent "undefined" as "inflation not accelerating" —
    so NaN is restored explicitly rather than trusted to propagate on its own.
    """
    monthly = _to_month_end(cpiaucsl)
    infl_3m_ann = (monthly / monthly.shift(3)) ** 4 - 1
    infl_yoy_lagged = monthly.pct_change(12).shift(3)

    label = (infl_3m_ann > infl_yoy_lagged).astype(float)
    label[infl_3m_ann.isna() | infl_yoy_lagged.isna()] = float("nan")
    return label


def build_fred_label_set(
    cfnai_ma3: pd.Series,
    usrec: pd.Series,
    cpiaucsl: pd.Series,
    label_lag_months: int = 1,
) -> FredLabelSet:
    return FredLabelSet(
        growth=growth_label(cfnai_ma3),
        growth_recession=recession_label(usrec),
        inflation=inflation_label(cpiaucsl),
        label_lag_months=label_lag_months,
    )


# Same warm-up `training/baseline.py`'s `baseline_signal` uses for its own
# expanding-window feature composite — not imported from there to avoid a
# cross-module dependency for one constant; the two are free to diverge later,
# they just happen to agree today.
MIN_OBSERVATIONS = 24


def _asset_monthly_return(price: pd.Series) -> pd.Series:
    """Monthly % change from a raw price series, after reindexing onto calendar
    month-ends via `_to_month_end` — for a daily series (every asset here is a
    yfinance ETF/futures close) this takes each month's last trading-day close,
    exactly the "month-end price" a monthly return needs; `_to_month_end` is
    exact for the already-monthly FRED series above too, so this one function
    serves both without branching on frequency.
    """
    monthly = _to_month_end(price)
    result: pd.Series = monthly.pct_change()
    return result


def _signed_composite_label(
    returns_by_asset: dict[str, pd.Series], signs: dict[str, int]
) -> pd.Series:
    """Combines several signed monthly-return series into one 0.0/1.0 label,
    the same method `training/baseline.py`'s `baseline_signal` uses for FRED
    feature composites: each asset is standardized on its own causal expanding
    mean/std (so no asset's native volatility — equities vs. a yield-sensitive
    bond ETF — dominates the average), multiplied by its sign, and averaged.
    `>= 0` composite is `1.0`, matching `growth_label`'s own threshold
    convention (an exact tie rounds "up," a rare case not worth a third label).
    A row with some but not all assets available still gets a composite (`.mean`
    skips NaN columns); a row with none does not (`.dropna()` at the end).
    """
    combined = pd.concat(returns_by_asset, axis=1)
    expanding_mean = combined.expanding(min_periods=MIN_OBSERVATIONS).mean()
    expanding_std = combined.expanding(min_periods=MIN_OBSERVATIONS).std()
    z = (combined - expanding_mean) / expanding_std
    sign_row = pd.Series(signs)
    composite = (z * sign_row).mean(axis=1).dropna()
    return (composite >= 0).astype(float)


def growth_label_stock_indices(
    equities: pd.Series, treasuries: pd.Series, credit: pd.Series
) -> pd.Series:
    """Bridgewater All Weather growth proxy: equities and credit outperforming
    is "risk-on" (growth up, sign +1 each); government bonds ("treasuries")
    rallying is the growth-down flight-to-safety signal (sign -1) — see
    `StockIndicesLabelSet`'s docstring for the full quadrant reasoning.
    """
    returns = {
        "equities": _asset_monthly_return(equities),
        "treasuries": _asset_monthly_return(treasuries),
        "credit": _asset_monthly_return(credit),
    }
    signs = {"equities": 1, "treasuries": -1, "credit": 1}
    return _signed_composite_label(returns, signs)


def inflation_label_stock_indices(
    gold: pd.Series, commodities: pd.Series, treasuries: pd.Series
) -> pd.Series:
    """Bridgewater All Weather inflation proxy: gold and commodities
    outperforming is the inflation-up signal (sign +1 each); government bonds
    are the inflation-down signal (sign -1, nominal bonds are hurt by rising
    inflation) — the same "treasuries" asset as `growth_label_stock_indices`,
    deliberately reused with a sign on both axes (brief's "Bonds' axis"
    resolution: bonds genuinely react to both growth and inflation surprises).
    """
    returns = {
        "gold": _asset_monthly_return(gold),
        "commodities": _asset_monthly_return(commodities),
        "treasuries": _asset_monthly_return(treasuries),
    }
    signs = {"gold": 1, "commodities": 1, "treasuries": -1}
    return _signed_composite_label(returns, signs)


def build_stock_indices_label_set(
    equities: pd.Series,
    treasuries: pd.Series,
    gold: pd.Series,
    commodities: pd.Series,
    credit: pd.Series,
    label_lag_months: int = 0,
) -> StockIndicesLabelSet:
    return StockIndicesLabelSet(
        growth=growth_label_stock_indices(equities, treasuries, credit),
        inflation=inflation_label_stock_indices(gold, commodities, treasuries),
        label_lag_months=label_lag_months,
    )
