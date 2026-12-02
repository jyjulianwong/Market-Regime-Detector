from typing import Any

import numpy as np
import pandas as pd

from market_regime_detector.common.feature_config import Axis, FeatureConfig
from market_regime_detector.training.benchmarks import (
    calibrated_persistence_baseline,
    climatology_baseline,
    fixed_rule_baseline,
    logistic_baseline,
)
from market_regime_detector.training.build_model import HMMHyperparameters
from market_regime_detector.training.evaluation import walk_forward_evaluate
from market_regime_detector.training.labels import FredLabelSet, StockIndicesLabelSet
from market_regime_detector.training.occupancy import build_occupancy_report
from market_regime_detector.training.scoring import (
    CLIP_EPS,
    accuracy,
    auc,
    brier,
    calibration_table,
    detection_lag,
    flip_rate_per_year,
    log_loss,
    mean_regime_duration_months,
    quadrant_log_loss,
)

AXES = ("growth", "inflation")
MODEL_NAMES = ("climatology", "persistence", "rule", "logistic", "hmm_current")
# "rule"/"hmm_current" produce one p_up series regardless of which ground
# truth scores them; "climatology"/"persistence"/"logistic" are each literally
# fit *to* a label (a base rate, a calibrated transition probability, a
# supervised regression), so they must be refit separately per label set —
# see `_label_independent_series`/`_label_dependent_series` below.
LABEL_INDEPENDENT_MODEL_NAMES = ("rule", "hmm_current")
LABEL_DEPENDENT_MODEL_NAMES = ("climatology", "persistence", "logistic")
# Three independent ground truths, not two: `stock_indices_current` and
# `stock_indices_lagging` both come from `StockIndicesLabelSet` (same asset
# composites), just re-dated differently (see that class's docstring) — they
# answer genuinely different questions ("did markets concurrently move with
# the regime" vs. "did markets, re-timed for their ~3-month lead over
# CFNAI/CPI, anticipate the regime"), so both get their own full scoring pass,
# including their own refit of every `LABEL_DEPENDENT_MODEL_NAMES` baseline.
LABEL_SETS = ("fred", "stock_indices_current", "stock_indices_lagging")
DEFAULT_DEV_END = pd.Timestamp("2016-12-31")


def _walk_forward_series(result: pd.DataFrame) -> pd.Series:
    """`walk_forward_evaluate`/`logistic_baseline` both return a `decision_date`/
    `p_up`/`label`/`fold_id` DataFrame — this is the one place both get turned
    into the plain `p_up` series every other function in this module works with.
    """
    if result.empty:
        return pd.Series(dtype=float)
    series: pd.Series = pd.Series(
        result["p_up"].to_numpy(), index=pd.DatetimeIndex(result["decision_date"])
    )
    return series


def _label_independent_series(
    axis_df: pd.DataFrame,
    feature_config: FeatureConfig,
    axis: Axis,
    hyperparameters: HMMHyperparameters,
) -> tuple[dict[str, pd.Series], dict[str, list[dict[str, Any]]], pd.DataFrame]:
    """`rule`'s and `hmm_current`'s `p_up` series for one axis — the two models
    whose prediction doesn't depend on which ground truth you intend to score it
    against, so this runs once per axis and is shared across every label set.
    Also returns each model's skipped-fold records (`rule` never has any; only
    the HMM has a fold-fitting step that can be skipped) and the HMM's own raw
    walk-forward result (kept whole, with its `fold_fits`/`fold_id` attrs/column
    intact, for `build_occupancy_report` — `_walk_forward_series` above collapses
    those away).
    """
    feature_defs = [f for f in feature_config.features if f.axis == axis]
    hp = hyperparameters

    hmm_result = walk_forward_evaluate(
        axis_df,
        feature_defs,
        initial_window_months=hp.initial_window_months,
        refit_every_months=hp.refit_every_months,
        n_restarts=hp.n_restarts,
        covariance_type=hp.covariance_type,
        min_state_duration_months=hp.min_state_duration_months,
        composite_separation_margin=hp.composite_separation_margin,
        random_state=hp.random_state,
        scaler_clip=hp.scaler_clip,
        scaler_method=hp.scaler_method,
    )

    series = {
        "rule": fixed_rule_baseline(axis_df, feature_defs, hp.initial_window_months),
        "hmm_current": _walk_forward_series(hmm_result),
    }
    skipped_folds = {
        "rule": [],
        "hmm_current": hmm_result.attrs.get("skipped_folds", []),
    }
    return series, skipped_folds, hmm_result


def _label_dependent_series(
    axis_df: pd.DataFrame,
    feature_config: FeatureConfig,
    axis: Axis,
    label: pd.Series,
    label_lag_months: int,
    hyperparameters: HMMHyperparameters,
) -> tuple[dict[str, pd.Series], dict[str, list[dict[str, Any]]]]:
    """`climatology`'s, `persistence`'s, and `logistic`'s `p_up` series for one
    axis — each of these is literally fit *to* `label` (a historical base rate,
    a calibrated transition probability, a supervised regression), so this must
    be called once per label set, never shared the way `_label_independent_series`
    is.
    """
    feature_defs = [f for f in feature_config.features if f.axis == axis]
    hp = hyperparameters

    logistic_result = logistic_baseline(
        axis_df,
        feature_defs,
        label,
        label_lag_months,
        initial_window_months=hp.initial_window_months,
        refit_every_months=hp.refit_every_months,
        scaler_clip=hp.scaler_clip,
        scaler_method=hp.scaler_method,
    )

    month_end_index = pd.DatetimeIndex(axis_df.index)
    series = {
        "climatology": climatology_baseline(
            label, month_end_index, label_lag_months, hp.initial_window_months
        ),
        "persistence": calibrated_persistence_baseline(
            label, month_end_index, label_lag_months, hp.initial_window_months
        ),
        "logistic": _walk_forward_series(logistic_result),
    }
    skipped_folds = {
        "climatology": [],
        "persistence": [],
        "logistic": logistic_result.attrs.get("skipped_folds", []),
    }
    return series, skipped_folds


def _per_row_log_loss(p: pd.Series, y: pd.Series) -> pd.Series:
    """Per-month log loss contributions, aligned and clipped the same way
    `scoring.log_loss` is — needed (rather than just the scalar mean) for the
    block-bootstrapped skill-score CI below.
    """
    aligned = pd.concat([p.rename("p"), y.rename("y")], axis=1, join="inner").dropna()
    p_clipped = aligned["p"].clip(CLIP_EPS, 1 - CLIP_EPS)
    losses: pd.Series = -(
        aligned["y"] * np.log(p_clipped) + (1 - aligned["y"]) * np.log(1 - p_clipped)
    )
    return losses


def _skill_ci(
    model_p: pd.Series, climatology_p: pd.Series, label: pd.Series, block: int, seed: int
) -> tuple[float, float, float]:
    """Block-bootstrap CI for the skill score `1 - mean(model_loss)/
    mean(climatology_loss)`, resampling the same month-blocks for both series'
    per-month losses together so each bootstrap replicate recomputes the full
    ratio — a plain CI on the mean *difference* of losses would answer a related
    but different question (an additive, not a relative, improvement).
    """
    model_losses = _per_row_log_loss(model_p, label)
    climatology_losses = _per_row_log_loss(climatology_p, label)
    common = model_losses.index.intersection(climatology_losses.index)
    model_arr = model_losses.loc[common].to_numpy()
    climatology_arr = climatology_losses.loc[common].to_numpy()
    n = len(common)

    point = 1.0 - model_arr.mean() / climatology_arr.mean() if n > 0 else float("nan")
    if n < block:
        return point, point, point

    rng = np.random.default_rng(seed)
    n_boot = 2000
    n_blocks_needed = -(-n // block)
    boot_skills = np.empty(n_boot)
    for i in range(n_boot):
        block_starts = rng.integers(0, n - block + 1, size=n_blocks_needed)
        model_resample = np.concatenate([model_arr[s : s + block] for s in block_starts])[:n]
        climatology_resample = np.concatenate(
            [climatology_arr[s : s + block] for s in block_starts]
        )[:n]
        boot_skills[i] = 1.0 - model_resample.mean() / climatology_resample.mean()

    low, high = np.percentile(boot_skills, [2.5, 97.5])
    return point, float(low), float(high)


def _model_metrics(
    model_p: pd.Series, climatology_p: pd.Series, label: pd.Series
) -> dict[str, Any]:
    table, ece = calibration_table(model_p, label)
    table_records = table.assign(bin=table["bin"].astype(str)).to_dict(orient="records")
    skill_point, skill_low, skill_high = _skill_ci(model_p, climatology_p, label, block=6, seed=0)

    aligned = pd.concat([model_p.rename("p"), label.rename("y")], axis=1, join="inner").dropna()
    return {
        "n_months": len(aligned),
        "log_loss": log_loss(model_p, label),
        "brier": brier(model_p, label),
        "skill_vs_climatology": skill_point,
        "skill_vs_climatology_ci_low": skill_low,
        "skill_vs_climatology_ci_high": skill_high,
        "auc": auc(model_p, label),
        "accuracy": accuracy(model_p, label),
        "expected_calibration_error": ece,
        "calibration_table": table_records,
        "flip_rate_per_year": flip_rate_per_year(model_p),
        "mean_regime_duration_months": mean_regime_duration_months(model_p),
    }


def _split_index(common: pd.DatetimeIndex, dev_end: pd.Timestamp, split: str) -> pd.DatetimeIndex:
    if split == "all":
        return common
    if split == "dev":
        return common[common <= dev_end]
    if split == "holdout":
        return common[common > dev_end]
    raise ValueError(f"unknown split {split!r}; expected 'dev', 'holdout', or 'all'")


def run_evaluation(
    growth_df: pd.DataFrame,
    inflation_df: pd.DataFrame,
    fred_labels: FredLabelSet,
    stock_indices_labels: StockIndicesLabelSet,
    feature_config: FeatureConfig,
    hyperparameters: HMMHyperparameters,
    dev_end: pd.Timestamp = DEFAULT_DEV_END,
    include_holdout: bool = True,
) -> dict[str, Any]:
    """Scores the current (unmodified) model configuration against four causal
    baselines, over the exact same walk-forward test months the HMM itself
    produces — against **three independent ground truths** (`LABEL_SETS`):
    `fred_labels` ("did the economy actually grow/inflate," from official FRED
    releases), and two from `stock_indices_labels` (a Bridgewater All Weather
    asset-return composite — see `training/labels.StockIndicesLabelSet`):
    `stock_indices_current` ("did markets concurrently move as if it did") and
    `stock_indices_lagging` ("did markets, re-timed for their empirical ~3-month
    lead over CFNAI/CPI, anticipate that it did" — the fairer like-for-like
    comparison against `fred_labels`' own concurrent framing).

    Every label-related field in this report is computed once per
    `LABEL_SETS` member and nested under that label set's name (`[model] ->
    [label_set] -> [metric]`, not a `_fred`/`_stock_indices_current`/
    `_stock_indices_lagging`-suffixed key, to keep three label sets' worth of
    metrics readable) — including, for `climatology`/`persistence`/`logistic`
    (`LABEL_DEPENDENT_MODEL_NAMES`), the underlying `p_up` **prediction
    itself**, since those three models are each fit *to* a label, not just
    scored against one (`_label_dependent_series`). `rule`/`hmm_current`
    (`LABEL_INDEPENDENT_MODEL_NAMES`) share one prediction across all three
    label sets (`_label_independent_series`, called once per axis) — only
    their *scores* differ by label set, since scoring always combines a
    prediction with a particular label.

    Not nested by label set at all: `occupancy` (the HMM's own state
    structure, independent of any label) and `detection_lag_months` (scored
    against FRED's `growth_recession` specifically — no market-based recession
    proxy exists to invent one against). Within each model's per-split
    metrics, even `flip_rate_per_year`/`mean_regime_duration_months` (whose
    formula only takes `p`, never a label) are still nested under every label
    set like every other metric there — for `climatology`/`persistence`/
    `logistic` their *value* genuinely differs by label set (since `p` itself
    was refit per label set), and keeping every model's per-split dict the
    same shape beats a schema where only 3 of 5 models have three versions of
    a given key.

    Every number is computed on the **intersection** of months where every model
    being compared in that table has a prediction and the relevant label exists
    (the "same-month comparability rule") — each model's own raw coverage before
    that intersection is reported alongside it, never silently discarded without
    a trace.

    `axis_report["occupancy"]["hmm_current"]` (one per axis) is the HMM's own
    state-occupancy / state-means report (`training/occupancy.build_occupancy_report`)
    — independent of any split or label set, since it answers "what did the HMM
    actually learn" rather than "how good were its predictions." Nested under
    the model name, even though only `hmm_current` ever has one, for the same
    reason every other section of this report is keyed by model name — not
    because any other model has an occupancy report to add.

    `report["overall"]` mirrors every axis's own `splits` structure
    (`overall[split][model][label_set]`), but pools growth's and inflation's
    aligned predictions/labels (within one label set) into one sample per model
    before recomputing `log_loss`/`brier`/`auc`/`accuracy` from scratch — a
    genuinely different number from averaging the two axes' own metrics, not
    just a convenience alias for them.
    """
    axis_dfs = {Axis.GROWTH: growth_df, Axis.INFLATION: inflation_df}
    labels_by_set: dict[str, FredLabelSet | StockIndicesLabelSet] = {
        "fred": fred_labels,
        "stock_indices_current": stock_indices_labels,
        "stock_indices_lagging": stock_indices_labels,
    }
    axis_labels_by_set: dict[str, dict[Axis, pd.Series]] = {
        "fred": {Axis.GROWTH: fred_labels.growth, Axis.INFLATION: fred_labels.inflation},
        "stock_indices_current": {
            Axis.GROWTH: stock_indices_labels.growth_current,
            Axis.INFLATION: stock_indices_labels.inflation_current,
        },
        "stock_indices_lagging": {
            Axis.GROWTH: stock_indices_labels.growth_lagging,
            Axis.INFLATION: stock_indices_labels.inflation_lagging,
        },
    }
    usrec_monthly = 1.0 - fred_labels.growth_recession

    splits = ("dev", "holdout", "all") if include_holdout else ("dev", "all")

    report: dict[str, Any] = {
        "label_lag_months_fred": fred_labels.label_lag_months,
        "label_lag_months_stock_indices_current": stock_indices_labels.label_lag_months,
        "label_lag_months_stock_indices_lagging": stock_indices_labels.label_lag_months,
        "stock_indices_leading_indicator_lag_months": (
            stock_indices_labels.leading_indicator_lag_months
        ),
        "dev_split_end_date": dev_end.date().isoformat(),
        "include_holdout_split": include_holdout,
        "axes": {},
    }

    series_by_set_axis: dict[str, dict[Axis, dict[str, pd.Series]]] = {ls: {} for ls in LABEL_SETS}
    common_by_set_axis: dict[str, dict[Axis, pd.DatetimeIndex]] = {ls: {} for ls in LABEL_SETS}

    for axis in (Axis.GROWTH, Axis.INFLATION):
        axis_df = axis_dfs[axis]
        independent_series, independent_skipped, hmm_result = _label_independent_series(
            axis_df, feature_config, axis, hyperparameters
        )

        axis_report: dict[str, Any] = {
            "occupancy": {"hmm_current": build_occupancy_report(hmm_result)},
            "splits": {split: {} for split in splits},
        }

        for label_set in LABEL_SETS:
            label = axis_labels_by_set[label_set][axis]
            dependent_series, dependent_skipped = _label_dependent_series(
                axis_df,
                feature_config,
                axis,
                label,
                labels_by_set[label_set].label_lag_months,
                hyperparameters,
            )
            series = {**dependent_series, **independent_series}
            skipped_folds = {**dependent_skipped, **independent_skipped}
            series_by_set_axis[label_set][axis] = series

            common = pd.DatetimeIndex(label.dropna().index)
            for model_series in series.values():
                common = common.intersection(pd.DatetimeIndex(model_series.dropna().index))
            common_by_set_axis[label_set][axis] = common

            axis_report[f"coverage_{label_set}"] = {
                model: {
                    "n_months_available": int(series[model].dropna().shape[0]),
                    "n_months_in_comparison": int(len(common)),
                }
                for model in MODEL_NAMES
            }
            axis_report[f"skipped_folds_{label_set}"] = skipped_folds

            for split in splits:
                split_index = _split_index(common, dev_end, split)
                climatology_p = series["climatology"].loc[split_index]
                split_label = label.loc[split_index]
                for model in MODEL_NAMES:
                    metrics = _model_metrics(
                        series[model].loc[split_index], climatology_p, split_label
                    )
                    axis_report["splits"][split].setdefault(model, {})[label_set] = metrics

        fred_series = series_by_set_axis["fred"][axis]
        axis_report["detection_lag_months"] = {
            model: detection_lag(fred_series[model], usrec_monthly) for model in MODEL_NAMES
        }

        report["axes"][axis.value] = axis_report

    # Quadrant-level log loss per model, per label set: needs both axes'
    # predictions AND both axes' true labels (from the same label set) on the
    # same month, a separate (narrower) intersection from either axis's own
    # comparison window above.
    for label_set in LABEL_SETS:
        quadrant_by_split: dict[str, dict[str, float]] = {split: {} for split in splits}
        growth_series = series_by_set_axis[label_set][Axis.GROWTH]
        inflation_series = series_by_set_axis[label_set][Axis.INFLATION]
        growth_label = axis_labels_by_set[label_set][Axis.GROWTH]
        inflation_label = axis_labels_by_set[label_set][Axis.INFLATION]
        for model in MODEL_NAMES:
            common_quadrant = (
                pd.DatetimeIndex(growth_series[model].dropna().index)
                .intersection(pd.DatetimeIndex(inflation_series[model].dropna().index))
                .intersection(pd.DatetimeIndex(growth_label.dropna().index))
                .intersection(pd.DatetimeIndex(inflation_label.dropna().index))
            )
            for split in splits:
                split_index = _split_index(common_quadrant, dev_end, split)
                quadrant_by_split[split][model] = quadrant_log_loss(
                    growth_series[model].loc[split_index],
                    inflation_series[model].loc[split_index],
                    growth_label.loc[split_index],
                    inflation_label.loc[split_index],
                )
        report[f"quadrant_log_loss_{label_set}"] = quadrant_by_split

    # "overall": growth's and inflation's aligned (p, label) pairs pooled into
    # one sample per model/split/label-set, then log_loss/brier/auc/accuracy
    # recomputed from that pooled sample — concatenated as plain arrays (via a
    # fresh RangeIndex), never via an index-based pd.concat, since both axes
    # share the same decision-date index and an index join would multiply rows
    # instead of stacking them.
    overall_by_split: dict[str, dict[str, dict[str, Any]]] = {split: {} for split in splits}
    for split in splits:
        for model in MODEL_NAMES:
            model_metrics: dict[str, Any] = {}
            for label_set in LABEL_SETS:
                split_index_by_axis = {
                    axis: _split_index(common_by_set_axis[label_set][axis], dev_end, split)
                    for axis in (Axis.GROWTH, Axis.INFLATION)
                }
                frames = [
                    pd.concat(
                        [
                            series_by_set_axis[label_set][axis][model]
                            .loc[split_index_by_axis[axis]]
                            .rename("p"),
                            axis_labels_by_set[label_set][axis]
                            .loc[split_index_by_axis[axis]]
                            .rename("y"),
                        ],
                        axis=1,
                        join="inner",
                    ).dropna()
                    for axis in (Axis.GROWTH, Axis.INFLATION)
                ]
                pooled = pd.concat(frames, ignore_index=True)
                model_metrics[label_set] = {
                    "log_loss": log_loss(pooled["p"], pooled["y"]),
                    "brier": brier(pooled["p"], pooled["y"]),
                    "auc": auc(pooled["p"], pooled["y"]),
                    "accuracy": accuracy(pooled["p"], pooled["y"]),
                }
            overall_by_split[split][model] = model_metrics
    report["overall"] = overall_by_split

    return report


def _axis_split_table(axis_report: dict[str, Any], split: str, label_set: str) -> str:
    split_metrics = axis_report["splits"][split]
    rows = []
    for model in MODEL_NAMES:
        m = split_metrics[model][label_set]
        skill = (
            f"{m['skill_vs_climatology']:.3f} "
            f"[{m['skill_vs_climatology_ci_low']:.3f}, "
            f"{m['skill_vs_climatology_ci_high']:.3f}]"
        )
        auc_value = m["auc"]
        rows.append(
            {
                "model": model,
                "n": m["n_months"],
                "log_loss": round(m["log_loss"], 4),
                "skill_vs_climatology [95% CI]": skill,
                "auc": round(auc_value, 3) if auc_value is not None else None,
                "accuracy": round(m["accuracy"], 3),
                "ece": round(m["expected_calibration_error"], 4),
            }
        )
    return pd.DataFrame(rows).to_markdown(index=False)


def _behavior_table(axis_report: dict[str, Any], split: str, label_set: str) -> str:
    split_metrics = axis_report["splits"][split]
    rows = []
    for model in MODEL_NAMES:
        m = split_metrics[model][label_set]
        rows.append(
            {
                "model": model,
                "flip_rate_per_year": round(m["flip_rate_per_year"], 2),
                "mean_regime_duration_months": round(m["mean_regime_duration_months"], 2),
            }
        )
    return pd.DataFrame(rows).to_markdown(index=False)


def _coverage_table(axis_report: dict[str, Any], label_set: str) -> str:
    coverage = axis_report[f"coverage_{label_set}"]
    rows = [
        {
            "model": model,
            "n_months_available": coverage[model]["n_months_available"],
            "n_months_in_comparison": coverage[model]["n_months_in_comparison"],
        }
        for model in MODEL_NAMES
    ]
    return pd.DataFrame(rows).to_markdown(index=False)


def _occupancy_overall_table(axis_report: dict[str, Any]) -> str:
    overall = axis_report["occupancy"]["hmm_current"]["overall"]
    rows = [
        {
            "state": state,
            "n_months": stats["n_months"],
            "fraction": round(stats["fraction"], 3),
            "first_date": stats["first_date"],
            "last_date": stats["last_date"],
        }
        for state, stats in overall.items()
    ]
    if not rows:
        return "No evaluated months (every fold skipped)."
    return pd.DataFrame(rows).to_markdown(index=False)


def _occupancy_by_fold_table(axis_report: dict[str, Any]) -> str:
    by_fold = axis_report["occupancy"]["hmm_current"]["by_fold"]
    if not by_fold:
        return "No evaluated folds."
    feature_names = sorted(next(iter(by_fold[0]["state_means"].values())).keys())
    rows = []
    for fold in by_fold:
        for state, means in fold["state_means"].items():
            occupancy = fold["occupancy"].get(state, {})
            row: dict[str, Any] = {
                "fold_id": fold["fold_id"],
                "test_start": fold["test_start"],
                "test_end": fold["test_end"],
                "state": state,
                "fraction": round(occupancy["fraction"], 3) if occupancy else 0.0,
            }
            for name in feature_names:
                row[name] = round(means[name], 2)
            rows.append(row)
    return pd.DataFrame(rows).to_markdown(index=False)


def _quadrant_table(report: dict[str, Any], label_set: str) -> str:
    quadrant = report[f"quadrant_log_loss_{label_set}"]
    rows = []
    for model in MODEL_NAMES:
        row: dict[str, Any] = {"model": model}
        for split, by_model in quadrant.items():
            row[f"{split}_log_loss"] = round(by_model[model], 4)
        rows.append(row)
    return pd.DataFrame(rows).to_markdown(index=False)


def _overall_table(report: dict[str, Any], split: str, label_set: str) -> str:
    split_metrics = report["overall"][split]
    rows = []
    for model in MODEL_NAMES:
        m = split_metrics[model][label_set]
        auc_value = m["auc"]
        rows.append(
            {
                "model": model,
                "log_loss": round(m["log_loss"], 4),
                "brier": round(m["brier"], 4),
                "auc": round(auc_value, 3) if auc_value is not None else None,
                "accuracy": round(m["accuracy"], 3),
            }
        )
    return pd.DataFrame(rows).to_markdown(index=False)


def _detection_lag_section(report: dict[str, Any]) -> str:
    growth_report = report["axes"]["growth"]
    lags = growth_report["detection_lag_months"]
    lines = ["| model | detection lags (months, per recession) |", "|---|---|"]
    for model in MODEL_NAMES:
        values = ", ".join("never" if lag is None else str(lag) for lag in lags[model])
        lines.append(f"| {model} | {values or '(no recessions in scored window)'} |")
    return "\n".join(lines)


def _skipped_folds_section(report: dict[str, Any], label_set: str) -> str:
    lines = []
    for axis_name in AXES:
        axis_report = report["axes"][axis_name]
        for model in MODEL_NAMES:
            for fold in axis_report[f"skipped_folds_{label_set}"][model]:
                lines.append(
                    f"- **{axis_name}/{model}**, fold {fold['fold_id']} "
                    f"(test {fold['test_start']} to {fold['test_end']}): {fold['reason']}"
                )
    return "\n".join(lines) if lines else "None."


_LABEL_SET_TITLES = {
    "fred": "FRED ground truth (did the economy actually grow/inflate)",
    "stock_indices_current": (
        "Stock-indices ground truth, concurrent (did markets move this same month as if it did)"
    ),
    "stock_indices_lagging": (
        "Stock-indices ground truth, re-timed for markets' empirical lead over "
        "FRED (did markets, ~3 months earlier, anticipate that it did)"
    ),
}


def _render_label_set_report(
    report: dict[str, Any], label_set: str, splits_present: tuple[str, ...]
) -> str:
    """Everything that's label-related renders once per `LABEL_SETS` member —
    the mirror image of how `run_evaluation` suffixes every label-related field
    in the JSON it's rendering."""
    axis_sections = []
    for axis_name in AXES:
        axis_report = report["axes"][axis_name]
        split_sections = []
        for split in splits_present:
            split_sections.append(
                f"### {split}\n\n{_axis_split_table(axis_report, split, label_set)}\n\n"
                f"#### Behaviour ({split})\n\n{_behavior_table(axis_report, split, label_set)}"
            )
        axis_sections.append(
            f"## {axis_name.capitalize()} axis\n\n"
            + "\n\n".join(split_sections)
            + f"\n\n### Coverage\n\n{_coverage_table(axis_report, label_set)}"
        )

    overall_sections = "".join(
        f"### {split}\n\n{_overall_table(report, split, label_set)}\n\n" for split in splits_present
    )

    return (
        f"# Scored against {_LABEL_SET_TITLES[label_set]}\n\n"
        + "".join(s + chr(10) + chr(10) for s in axis_sections)
        + f"## Overall (growth + inflation pooled)\n\n{overall_sections}"
        f"## Quadrant-level log loss\n\n{_quadrant_table(report, label_set)}\n\n"
        f"## Walk-forward coverage gaps (skipped folds)\n\n"
        f"{_skipped_folds_section(report, label_set)}\n"
    )


def render_evaluation_markdown(report: dict[str, Any], metadata: dict[str, Any]) -> str:
    """Human-readable companion to the full `evaluation.json` this report dict
    becomes — one table per axis x split x label-set (rows=models), plus
    quadrant, behaviour, coverage/skips per label set, and the shared
    (label-independent) HMM occupancy/detection-lag sections, matching
    `training/report.render_model_card`'s own "give a human the numbers, not
    just a verdict" style.
    """
    splits_present = (
        ("dev", "holdout", "all") if report["include_holdout_split"] else ("dev", "all")
    )

    occupancy_sections = [
        f"## {axis_name.capitalize()} axis\n\n"
        f"### HMM state occupancy (is a state just one episode?)\n\n"
        f"{_occupancy_overall_table(report['axes'][axis_name])}\n\n"
        "#### By fold (per-feature emission means, z-units)\n\n"
        f"{_occupancy_by_fold_table(report['axes'][axis_name])}"
        for axis_name in AXES
    ]

    label_set_sections = [
        _render_label_set_report(report, label_set, splits_present) for label_set in LABEL_SETS
    ]

    return f"""# Evaluation report

Dataset `{metadata.get("dataset_id")}`, feature config `{metadata.get("feature_config_version")}`
(hash `{metadata.get("feature_config_hash")}`), git sha `{metadata.get("git_sha")}`.
Scored `{metadata.get("date_start")}` to `{metadata.get("date_end")}`.
Label lag: {report["label_lag_months_fred"]} month(s) (FRED), \
{report["label_lag_months_stock_indices_current"]} month(s) (stock indices, both versions — \
market data has no publication delay). Dev/holdout split at
`{report["dev_split_end_date"]}`
({"holdout included" if report["include_holdout_split"] else "holdout omitted"}).

## Label definitions (pre-registered, see training/labels.py)

**FRED ground truth:**

- **growth**: 1.0 if CFNAI-MA3 > 0, else 0.0.
- **growth_recession** (secondary, sanity check only): 1 - USREC.
- **inflation**: 1.0 if 3-month-annualized CPI inflation exceeds its own
  trailing year-over-year rate 3 months prior, else 0.0.

**Stock-indices ground truth** (Bridgewater All Weather quadrant mapping,
combined the same sign-weighted-composite way `training/baseline.py` combines
FRED feature composites — see `training/labels.py`'s `StockIndicesLabelSet`
docstring for the full reasoning), in **two** versions:

- **growth**: sign-weighted composite of equities (+1), credit (+1), and
  government bonds (-1) monthly returns; 1.0 if the composite is >= 0.
- **inflation**: sign-weighted composite of gold (+1), commodities (+1), and
  government bonds (-1) monthly returns; 1.0 if the composite is >= 0.
- **`_current`**: the composite above, dated at its own month-end — "did
  markets move this calendar month the way the regime would predict."
- **`_lagging`**: the same composite, re-dated \
`{report["stock_indices_leading_indicator_lag_months"]}` months later. Markets
  are a well-documented leading indicator of realized macro data, not a
  same-month mirror of it — this project's own empirical check (correlating
  each composite against its FRED counterpart at lags -6..+6 months) found the
  strongest same-direction relationship with the market composite leading by
  2-3 months (peak correlation ~0.34 for growth at a 3-month lead, ~0.51 for
  inflation at a 2-month lead, vs. ~0 at lag 0 for both). `_lagging` re-times
  the market signal onto the month it was actually anticipating, so it asks
  the *same* question the `_fred` label set does ("did the nowcast match the
  eventually-realized state of this month"), just sourced from re-timed market
  data instead of official statistics. `_current` is kept alongside it
  deliberately — it answers a genuinely different question (concurrent market
  agreement, not re-timed realized-state agreement), not a strictly worse
  version of `_lagging`.

## Caveats

- Walk-forward's filtered posterior is re-run from the first month through each
  fold's test window under that fold's refit parameters, keeping only the test
  months (`training/evaluation.walk_forward_evaluate`), so the filter's memory
  carries across refit boundaries, as in production inference.
- Small sample: wide confidence intervals are expected and should not be
  over-interpreted as "no difference."
- `rule`/`hmm_current` produce one prediction regardless of label set, so only
  their *scores* differ between the three sections below; `climatology`/
  `persistence`/`logistic` are refit separately per label set, so their
  predictions genuinely differ too.

# HMM internals (label-independent)

{"".join(s + chr(10) + chr(10) for s in occupancy_sections)}## Recession detection lag (growth axis)

Scored against FRED's `growth_recession` only — no market-based recession
proxy exists to score this against the stock-indices ground truth instead.

{_detection_lag_section(report)}

{"".join(s + chr(10) + chr(10) for s in label_set_sections)}"""
