#!/usr/bin/env python3
"""Score a named `FeatureConfig` (default `v1`, see `common.feature_config.FEATURE_CONFIGS`)
with `training.build_model.DEFAULT_HYPERPARAMETERS` against four causal baselines,
scored against two independent ground truths (FRED macro data and a Bridgewater
All Weather stock-indices composite — see `training/labels.py`), writing
`evaluation.json` and `evaluation.md` to `--output-dir`.

Usage:
    uv run python scripts/evaluate_model.py --start 2000-01-01 \
        --output-dir ./evaluation/allweather-hmm2naive-us/v1-baseline
    uv run python scripts/evaluate_model.py --start 2000-01-01 \
        --output-dir ./evaluation/allweather-hmm2naive-us/dev --dev-end 2018-12-31 --dev-only
    uv run python scripts/evaluate_model.py --start 2000-01-01 \
        --output-dir ./evaluation/allweather-hmm2naive-us/v3 --feature-config v3

A thin wrapper around `market_regime_detector.training` — no scoring logic of its
own. This never changes features, hyperparameters, or the model itself; it only
measures what's already there.
"""

import argparse
import json
import logging
import math
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pandas as pd

from market_regime_detector.common.aws_s3 import get_s3_client
from market_regime_detector.common.feature_config import FEATURE_CONFIGS
from market_regime_detector.common.git_info import get_git_sha
from market_regime_detector.common.logging import configure_logging
from market_regime_detector.common.settings import get_settings
from market_regime_detector.ingestion.lake import read_series
from market_regime_detector.training.build_model import DEFAULT_HYPERPARAMETERS
from market_regime_detector.training.dataset import build_dataset
from market_regime_detector.training.harness import render_evaluation_markdown, run_evaluation
from market_regime_detector.training.labels import (
    build_fred_label_set,
    build_stock_indices_label_set,
)

if TYPE_CHECKING:
    # boto3-stubs is dev-only (see pyproject.toml) — never installed in a deployed
    # Lambda, so this import must not run at runtime, only during type-checking.
    from mypy_boto3_s3.client import S3Client

logger = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start", type=date.fromisoformat, required=True, help="Dataset start date (YYYY-MM-DD)."
    )
    parser.add_argument(
        "--end", type=date.fromisoformat, default=None, help="Dataset end date. Defaults to today."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Local directory to write results into."
    )
    parser.add_argument(
        "--dev-end",
        type=date.fromisoformat,
        default=date(2016, 12, 31),
        help="Last date in the dev split; everything after is holdout.",
    )
    parser.add_argument(
        "--dev-only",
        action="store_true",
        help="Omit the holdout split entirely (never compute it) — use while "
        "iterating, look at holdout only once at the end.",
    )
    parser.add_argument(
        "--feature-config",
        default="v1",
        choices=sorted(FEATURE_CONFIGS),
        help="Named FeatureConfig to evaluate (see common.feature_config.FEATURE_CONFIGS).",
    )
    return parser.parse_args()


def _label_series(s3: "S3Client", bucket: str, series_id: str) -> pd.Series:
    """Reads one ground-truth-label input series from the lake (FRED's
    CFNAIMA3/USREC/CPIAUCSL, or a stock-indices asset proxy — some of which,
    e.g. SPY/GC=F/DCOILWTICO, double as HMM feature inputs elsewhere) and
    collapses it to a plain date-indexed `pd.Series`. These are all non-vintage,
    so "take the last value per date" is a defensive dedupe, not a real vintage
    resolution — `realtime_start` already equals `date` for every row.
    """
    df = read_series(s3, bucket, series_id)
    result: pd.Series = df.sort_values("date").groupby("date")["value"].last()
    return result


def _json_safe(value: Any) -> Any:
    """`json.dumps` writes the bare literals `NaN`/`Infinity` by default, which
    are not valid JSON — `training/scoring.py` legitimately produces
    `float("nan")` for a split/model with no data to score (e.g. an empty
    calibration table), so this isn't a bug to fix upstream, just a value
    `run_evaluation`'s in-memory report (and `render_evaluation_markdown`,
    which prints `nan` as text just fine) can carry but `evaluation.json`
    can't. Recurses through dicts/lists only; `run_evaluation`'s report never
    contains any other container type.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    args = _parse_args()
    end = args.end if args.end is not None else date.today()

    feature_config = FEATURE_CONFIGS[args.feature_config]

    s3 = get_s3_client()
    logger.info(
        "building dataset from %s to %s with feature config %s",
        args.start,
        end,
        feature_config.version,
    )
    dataset = build_dataset(
        s3, settings.s3_bucket_name, pd.Timestamp(args.start), pd.Timestamp(end), feature_config
    )
    for warning in cast(list[str], dataset.manifest["warnings"]):
        logger.warning(warning)

    cfnai = _label_series(s3, settings.s3_bucket_name, "CFNAIMA3")
    cpiaucsl = _label_series(s3, settings.s3_bucket_name, "CPIAUCSL")
    usrec = _label_series(s3, settings.s3_bucket_name, "USREC")
    fred_labels = build_fred_label_set(cfnai, usrec, cpiaucsl)

    # Stock-indices ground truth (Bridgewater All Weather asset-class proxies
    # — see `training/labels.py`'s `StockIndicesLabelSet`). Equities/gold/
    # commodities (SPY/GC=F/DCOILWTICO) are already in the lake as HMM feature
    # inputs, reused here deliberately; TLT/LQD (government/credit) are
    # evaluation-only (`ingestion/series_catalog.EVALUATION_SERIES`).
    equities = _label_series(s3, settings.s3_bucket_name, "SPY")
    treasuries = _label_series(s3, settings.s3_bucket_name, "TLT")
    gold = _label_series(s3, settings.s3_bucket_name, "GC=F")
    commodities = _label_series(s3, settings.s3_bucket_name, "DCOILWTICO")
    credit = _label_series(s3, settings.s3_bucket_name, "LQD")
    stock_indices_labels = build_stock_indices_label_set(
        equities, treasuries, gold, commodities, credit
    )

    report = run_evaluation(
        dataset.growth_df,
        dataset.inflation_df,
        fred_labels,
        stock_indices_labels,
        feature_config,
        DEFAULT_HYPERPARAMETERS,
        dev_end=pd.Timestamp(args.dev_end),
        include_holdout=not args.dev_only,
    )

    metadata = {
        "dataset_id": dataset.manifest["dataset_id"],
        "feature_config_version": dataset.manifest["feature_config_version"],
        "feature_config_hash": dataset.manifest["feature_config_hash"],
        "git_sha": get_git_sha(),
        "date_start": dataset.manifest["date_start"],
        "date_end": dataset.manifest["date_end"],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(_json_safe(report), indent=2, default=str)
    )
    (args.output_dir / "evaluation.md").write_text(render_evaluation_markdown(report, metadata))
    logger.info("evaluation written to %s", args.output_dir)


if __name__ == "__main__":
    main()
