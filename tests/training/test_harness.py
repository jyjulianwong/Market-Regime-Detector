import numpy as np
import pandas as pd

from market_regime_detector.common.feature_config import (
    Axis,
    FeatureConfig,
    FeatureDefinition,
    Frequency,
)
from market_regime_detector.training.build_model import HMMHyperparameters
from market_regime_detector.training.harness import (
    AXES,
    LABEL_SETS,
    MODEL_NAMES,
    render_evaluation_markdown,
    run_evaluation,
)
from market_regime_detector.training.labels import FredLabelSet, StockIndicesLabelSet

# Every metric `_model_metrics` (harness.py) produces per model/split — each
# gets a copy nested under every `LABEL_SETS` member in the final report (see
# `run_evaluation`'s module docstring on why even label-independent-looking
# metrics like `flip_rate_per_year` still get a copy per label set for every
# model).
_SPLIT_METRIC_NAMES = (
    "n_months",
    "log_loss",
    "brier",
    "skill_vs_climatology",
    "skill_vs_climatology_ci_low",
    "skill_vs_climatology_ci_high",
    "auc",
    "accuracy",
    "expected_calibration_error",
    "calibration_table",
    "flip_rate_per_year",
    "mean_regime_duration_months",
)


def _feature(name: str, axis: Axis, sign: int) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        axis=axis,
        series_id=name.upper(),
        source="fred",
        native_frequency=Frequency.MONTHLY,
        vintage_aware=False,
        publication_lag_days=0,
        transform="identity",
        transform_params={},
        sign=sign,
    )


def _synthetic_two_regime_df(
    seed: int, n_per_block: int = 10, n_blocks: int = 8
) -> tuple[pd.DataFrame, pd.Series]:
    """Reuses `tests/training/test_build_model.py`'s synthetic two-regime pattern:
    alternating blocks of months with mean +2.0 ("up") / -2.0 ("down"), plus the
    ground-truth label that pattern is standing in for (perfectly known here,
    since this is synthetic — unlike `training/labels.py`'s real CFNAI/CPI-derived
    labels, which are themselves noisy proxies).
    """
    rng = np.random.default_rng(seed)
    blocks = []
    block_labels = []
    for block in range(n_blocks):
        is_up = block % 2 == 0
        mean = 2.0 if is_up else -2.0
        blocks.append(rng.normal(loc=mean, scale=0.3, size=(n_per_block, 2)))
        block_labels.extend([1.0 if is_up else 0.0] * n_per_block)
    data = np.concatenate(blocks, axis=0)
    dates = pd.date_range("2000-01-31", periods=len(data), freq="ME")
    axis_df = pd.DataFrame(data, columns=["f1", "f2"], index=dates)
    label = pd.Series(block_labels, index=dates)
    return axis_df, label


def _feature_config() -> FeatureConfig:
    return FeatureConfig(
        version="test",
        features=(
            _feature("f1", Axis.GROWTH, sign=1),
            _feature("f2", Axis.GROWTH, sign=1),
            _feature("f1", Axis.INFLATION, sign=1),
            _feature("f2", Axis.INFLATION, sign=1),
        ),
    )


def _hyperparameters() -> HMMHyperparameters:
    return HMMHyperparameters(
        n_restarts=2, initial_window_months=48, refit_every_months=12, random_state=0
    )


def _fred_label_set(growth_label: pd.Series, inflation_label: pd.Series) -> FredLabelSet:
    return FredLabelSet(
        growth=growth_label,
        growth_recession=growth_label,  # reused for the test; semantics don't matter here
        inflation=inflation_label,
        label_lag_months=1,
    )


def _synthetic_binary_label(index: pd.Index, seed: int) -> pd.Series:
    """An independent random 0.0/1.0 label aligned to `index`, deliberately
    uncorrelated with whatever label `_fred_label_set` is built from in the
    same test — so a test asserting the two label sets' metrics actually
    differ isn't just checking two copies of the same number.
    """
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 2, size=len(index)).astype(float)
    return pd.Series(values, index=index)


def _stock_indices_label_set(index: pd.Index) -> StockIndicesLabelSet:
    """Four independent synthetic series rather than a real `_current`/
    `_lagging` re-dated pair — this module only exercises `run_evaluation`'s
    plumbing of whatever `StockIndicesLabelSet` it's handed, not the re-dating
    itself (see `tests/training/test_labels.py` for that).
    """
    return StockIndicesLabelSet(
        growth_current=_synthetic_binary_label(index, seed=10),
        inflation_current=_synthetic_binary_label(index, seed=11),
        growth_lagging=_synthetic_binary_label(index, seed=12),
        inflation_lagging=_synthetic_binary_label(index, seed=13),
        label_lag_months=0,
    )


def test_run_evaluation_report_structure() -> None:
    growth_df, growth_label = _synthetic_two_regime_df(seed=0)
    inflation_df, inflation_label = _synthetic_two_regime_df(seed=1)
    fred_labels = _fred_label_set(growth_label, inflation_label)
    stock_indices_labels = _stock_indices_label_set(growth_df.index)

    report = run_evaluation(
        growth_df,
        inflation_df,
        fred_labels,
        stock_indices_labels,
        _feature_config(),
        _hyperparameters(),
        dev_end=growth_df.index[60],
    )

    assert report["label_lag_months_fred"] == 1
    assert report["label_lag_months_stock_indices_current"] == 0
    assert report["label_lag_months_stock_indices_lagging"] == 0
    assert report["stock_indices_leading_indicator_lag_months"] == 3

    assert set(report["axes"]) == set(AXES)
    for axis_name in AXES:
        axis_report = report["axes"][axis_name]
        assert set(axis_report["splits"]) == {"dev", "holdout", "all"}
        for split in ("dev", "holdout", "all"):
            split_metrics = axis_report["splits"][split]
            assert set(split_metrics) == set(MODEL_NAMES)
            for model in MODEL_NAMES:
                assert set(split_metrics[model]) == set(LABEL_SETS)
                for label_set in LABEL_SETS:
                    assert set(split_metrics[model][label_set]) == set(_SPLIT_METRIC_NAMES)
        for label_set in LABEL_SETS:
            assert set(axis_report[f"coverage_{label_set}"]) == set(MODEL_NAMES)
            assert set(axis_report[f"skipped_folds_{label_set}"]) == set(MODEL_NAMES)
        assert set(axis_report["detection_lag_months"]) == set(MODEL_NAMES)
        assert set(axis_report["occupancy"]) == {"hmm_current"}
        assert set(axis_report["occupancy"]["hmm_current"]) == {"overall", "by_fold"}
    for label_set in LABEL_SETS:
        assert set(report[f"quadrant_log_loss_{label_set}"]) == {"dev", "holdout", "all"}
        for split_quadrant in report[f"quadrant_log_loss_{label_set}"].values():
            assert set(split_quadrant) == set(MODEL_NAMES)

    assert set(report["overall"]) == {"dev", "holdout", "all"}
    for split_overall in report["overall"].values():
        assert set(split_overall) == set(MODEL_NAMES)
        for model_metrics in split_overall.values():
            assert set(model_metrics) == set(LABEL_SETS)
            for label_set in LABEL_SETS:
                assert set(model_metrics[label_set]) == {"log_loss", "brier", "auc", "accuracy"}


def test_run_evaluation_fred_and_stock_indices_scores_genuinely_differ() -> None:
    """A regression check against the easiest way this kind of per-label-set
    nesting breaks: accidentally reusing one label set's numbers for every
    nested copy. `rule`/`hmm_current` share one prediction between label sets,
    so if their nested log losses ever come out equal across all three label
    sets here, the label sets' ground truth stopped being threaded through
    independently.
    """
    growth_df, growth_label = _synthetic_two_regime_df(seed=0)
    inflation_df, inflation_label = _synthetic_two_regime_df(seed=1)
    fred_labels = _fred_label_set(growth_label, inflation_label)
    stock_indices_labels = _stock_indices_label_set(growth_df.index)

    report = run_evaluation(
        growth_df,
        inflation_df,
        fred_labels,
        stock_indices_labels,
        _feature_config(),
        _hyperparameters(),
        dev_end=growth_df.index[60],
    )

    m = report["axes"]["growth"]["splits"]["all"]["hmm_current"]
    losses = {label_set: m[label_set]["log_loss"] for label_set in LABEL_SETS}
    assert len(set(losses.values())) == len(LABEL_SETS)


def test_run_evaluation_intersection_is_shared_across_models_in_a_split() -> None:
    """Every model's `n_months_in_comparison` for a given axis **and label set**
    must be identical — it is, by construction, the same intersection index for
    every model within that label set, not a per-model figure.
    `n_months_available` can legitimately differ (e.g. a model with skipped
    folds), and the intersection itself can legitimately differ *between* label
    sets (different labels, different NaN patterns)."""
    growth_df, growth_label = _synthetic_two_regime_df(seed=0)
    inflation_df, inflation_label = _synthetic_two_regime_df(seed=1)
    fred_labels = _fred_label_set(growth_label, inflation_label)
    stock_indices_labels = _stock_indices_label_set(growth_df.index)

    report = run_evaluation(
        growth_df,
        inflation_df,
        fred_labels,
        stock_indices_labels,
        _feature_config(),
        _hyperparameters(),
        dev_end=growth_df.index[60],
    )

    for axis_name in AXES:
        for label_set in LABEL_SETS:
            coverage = report["axes"][axis_name][f"coverage_{label_set}"]
            n_in_comparison = {coverage[model]["n_months_in_comparison"] for model in MODEL_NAMES}
            assert len(n_in_comparison) == 1
            # And every split's n_months must be <= that shared intersection size.
            shared = next(iter(n_in_comparison))
            for split in ("dev", "holdout", "all"):
                for model in MODEL_NAMES:
                    m = report["axes"][axis_name]["splits"][split][model]
                    assert m[label_set]["n_months"] <= shared


def test_run_evaluation_include_holdout_false_omits_holdout_entirely() -> None:
    growth_df, growth_label = _synthetic_two_regime_df(seed=0)
    inflation_df, inflation_label = _synthetic_two_regime_df(seed=1)
    fred_labels = _fred_label_set(growth_label, inflation_label)
    stock_indices_labels = _stock_indices_label_set(growth_df.index)

    report = run_evaluation(
        growth_df,
        inflation_df,
        fred_labels,
        stock_indices_labels,
        _feature_config(),
        _hyperparameters(),
        dev_end=growth_df.index[60],
        include_holdout=False,
    )

    assert report["include_holdout_split"] is False
    for axis_name in AXES:
        assert set(report["axes"][axis_name]["splits"]) == {"dev", "all"}
    for label_set in LABEL_SETS:
        assert set(report[f"quadrant_log_loss_{label_set}"]) == {"dev", "all"}
    assert set(report["overall"]) == {"dev", "all"}


def test_render_evaluation_markdown_smoke_test() -> None:
    growth_df, growth_label = _synthetic_two_regime_df(seed=0)
    inflation_df, inflation_label = _synthetic_two_regime_df(seed=1)
    fred_labels = _fred_label_set(growth_label, inflation_label)
    stock_indices_labels = _stock_indices_label_set(growth_df.index)

    report = run_evaluation(
        growth_df,
        inflation_df,
        fred_labels,
        stock_indices_labels,
        _feature_config(),
        _hyperparameters(),
        dev_end=growth_df.index[60],
    )
    metadata = {
        "dataset_id": "ds-test",
        "feature_config_version": "test",
        "feature_config_hash": "deadbeef",
        "git_sha": "abc123",
        "date_start": "2000-01-31",
        "date_end": "2006-08-31",
    }

    markdown = render_evaluation_markdown(report, metadata)

    assert "# Evaluation report" in markdown
    assert "## Growth axis" in markdown
    assert "## Inflation axis" in markdown
    assert "## Overall (growth + inflation pooled)" in markdown
    assert "## Quadrant-level log loss" in markdown
    assert "## Recession detection lag" in markdown
    assert "## Walk-forward coverage gaps" in markdown
    assert "Scored against FRED ground truth" in markdown
    assert "Scored against Stock-indices ground truth, concurrent" in markdown
    assert "Scored against Stock-indices ground truth, re-timed" in markdown
    for model in MODEL_NAMES:
        assert model in markdown


def test_render_evaluation_markdown_without_holdout() -> None:
    growth_df, growth_label = _synthetic_two_regime_df(seed=0)
    inflation_df, inflation_label = _synthetic_two_regime_df(seed=1)
    fred_labels = _fred_label_set(growth_label, inflation_label)
    stock_indices_labels = _stock_indices_label_set(growth_df.index)

    report = run_evaluation(
        growth_df,
        inflation_df,
        fred_labels,
        stock_indices_labels,
        _feature_config(),
        _hyperparameters(),
        dev_end=growth_df.index[60],
        include_holdout=False,
    )

    markdown = render_evaluation_markdown(report, metadata={})

    assert "### holdout" not in markdown
    assert "### dev" in markdown
    assert "### all" in markdown
