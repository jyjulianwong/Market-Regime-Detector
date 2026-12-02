# Evaluation report

Dataset `ds-839d546c25bf6251`, feature config `v3`
(hash `c5e2fdfd01d4c517ec07fbe12a377cac6b26496aed4c78d492abe8a8cc2551e4`), git sha `2b05c988e11a4d22884e7ca0e7a1afed0e28e058`.
Scored `2000-01-01` to `2026-12-02`.
Label lag: 1 month(s) (FRED), 0 month(s) (stock indices, both versions — market data has no publication delay). Dev/holdout split at
`2016-12-31`
(holdout included).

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
- **`_lagging`**: the same composite, re-dated `3` months later. Markets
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

## Growth axis

### HMM state occupancy (is a state just one episode?)

| state   |   n_months |   fraction | first_date   | last_date   |
|:--------|-----------:|-----------:|:-------------|:------------|
| DOWN    |         54 |      0.581 | 2019-03-31   | 2026-11-30  |
| UP      |         39 |      0.419 | 2020-09-30   | 2026-08-31  |

#### By fold (per-feature emission means, z-units)

|   fold_id | test_start   | test_end   | state   |   fraction |   copper_gold_3m_momentum |   empire_state_level |   icsa_4wk_avg_change |   indpro_3m_change |   payems_3m_change |   t10y2y_level |
|----------:|:-------------|:-----------|:--------|-----------:|--------------------------:|---------------------:|----------------------:|-------------------:|-------------------:|---------------:|
|         0 | 2019-03-31   | 2020-02-29 | UP      |      0     |                     -0.22 |                -0.43 |                  0.05 |              -0.29 |               0.78 |           0.89 |
|         0 | 2019-03-31   | 2020-02-29 | DOWN    |      1     |                      0.48 |                 0.29 |                  0.15 |               0.16 |              -0.43 |          -0.58 |
|         1 | 2020-03-31   | 2021-02-28 | UP      |      0.5   |                      0.27 |                -0.12 |                 -0.01 |              -0.13 |               0.38 |           0.51 |
|         1 | 2020-03-31   | 2021-02-28 | DOWN    |      0.5   |                     -0.01 |                 0.44 |                  0.1  |               0.2  |              -0.24 |          -0.84 |
|         2 | 2021-03-31   | 2022-02-28 | UP      |      1     |                      0.37 |                -0.36 |                 -0.18 |              -0.06 |               0.54 |           0.7  |
|         2 | 2021-03-31   | 2022-02-28 | DOWN    |      0     |                      0.03 |                 0.42 |                  0.13 |               0.09 |              -0.31 |          -0.46 |
|         3 | 2022-03-31   | 2023-02-28 | UP      |      0.417 |                      0.8  |                 0.73 |                 -0.92 |               1.09 |               2.99 |           0.01 |
|         3 | 2022-03-31   | 2023-02-28 | DOWN    |      0.583 |                      0.06 |                -0.12 |                  0.01 |              -0.15 |              -0.23 |          -0    |
|         4 | 2023-03-31   | 2024-02-29 | UP      |      0.75  |                      0.22 |                 0.01 |                 -0.36 |               0.34 |               1.3  |           0.07 |
|         4 | 2023-03-31   | 2024-02-29 | DOWN    |      0.25  |                     -0.04 |                 0.06 |                  0.06 |              -0.16 |              -0.34 |          -0.09 |
|         5 | 2024-03-31   | 2025-02-28 | UP      |      0     |                      0.26 |                 0.07 |                 -0.47 |               0.48 |               1.61 |           0.09 |
|         5 | 2024-03-31   | 2025-02-28 | DOWN    |      1     |                     -0.06 |                -0.05 |                 -0.01 |              -0.14 |              -0.12 |          -0.01 |
|         6 | 2025-03-31   | 2026-02-28 | UP      |      0.25  |                      0.29 |                 0.18 |                 -0.41 |               0.5  |               1.31 |           0.62 |
|         6 | 2025-03-31   | 2026-02-28 | DOWN    |      0.75  |                     -0.03 |                -0.14 |                  0.04 |              -0.17 |              -0.22 |          -0.17 |
|         7 | 2026-03-31   | 2026-11-30 | UP      |      0.444 |                      0.51 |                 0.05 |                 -0.33 |               0.32 |               1.21 |           0.44 |
|         7 | 2026-03-31   | 2026-11-30 | DOWN    |      0.556 |                     -0.13 |                -0.12 |                  0.04 |              -0.06 |              -0.38 |          -0.18 |

## Inflation axis

### HMM state occupancy (is a state just one episode?)

| state   |   n_months |   fraction | first_date   | last_date   |
|:--------|-----------:|-----------:|:-------------|:------------|
| DOWN    |         71 |      0.317 | 2008-08-31   | 2026-11-30  |
| UP      |        153 |      0.683 | 2008-04-30   | 2026-10-31  |

#### By fold (per-feature emission means, z-units)

|   fold_id | test_start   | test_end   | state   |   fraction |   cpilfesl_3m_annualized_change |   dcoilwtico_3m_change |   dfii10_1m_change |   gasregw_12wk_change |   t10yie_1m_change |   t10yie_3m_change |
|----------:|:-------------|:-----------|:--------|-----------:|--------------------------------:|-----------------------:|-------------------:|----------------------:|-------------------:|-------------------:|
|         0 | 2008-04-30   | 2009-03-31 | UP      |      0.583 |                           -0.13 |                   0.31 |               0    |                  0.47 |               0.39 |               0.31 |
|         0 | 2008-04-30   | 2009-03-31 | DOWN    |      0.417 |                           -0.18 |                  -1.02 |              -0.15 |                 -1.2  |              -0.86 |              -1.14 |
|         1 | 2009-04-30   | 2010-03-31 | UP      |      1     |                            0.04 |                   0.27 |              -0.02 |                  0.33 |               0.32 |               0.14 |
|         1 | 2009-04-30   | 2010-03-31 | DOWN    |      0     |                           -0.33 |                  -2.01 |              -0.02 |                 -1.72 |              -1.05 |              -1.33 |
|         2 | 2010-04-30   | 2011-03-31 | UP      |      0.667 |                           -0.02 |                   0.31 |               0.01 |                  0.35 |               0.26 |               0.23 |
|         2 | 2010-04-30   | 2011-03-31 | DOWN    |      0.333 |                           -0.27 |                  -2.06 |              -0.02 |                 -1.85 |              -1.06 |              -1.36 |
|         3 | 2011-04-30   | 2012-03-31 | UP      |      0.667 |                            0.05 |                   0.33 |              -0.01 |                  0.39 |               0.34 |               0.26 |
|         3 | 2011-04-30   | 2012-03-31 | DOWN    |      0.333 |                           -0.21 |                  -1.77 |              -0.09 |                 -1.59 |              -1.14 |              -1.47 |
|         4 | 2012-04-30   | 2013-03-31 | UP      |      0.75  |                           -0.02 |                   0.37 |               0.03 |                  0.41 |               0.34 |               0.31 |
|         4 | 2012-04-30   | 2013-03-31 | DOWN    |      0.25  |                           -0.04 |                  -1.57 |              -0.18 |                 -1.37 |              -1.05 |              -1.42 |
|         5 | 2013-04-30   | 2014-03-31 | UP      |      0.833 |                           -0.09 |                   0.34 |               0.01 |                  0.39 |               0.28 |               0.32 |
|         5 | 2013-04-30   | 2014-03-31 | DOWN    |      0.167 |                            0.06 |                  -1.56 |              -0.31 |                 -1.28 |              -0.95 |              -1.53 |
|         6 | 2014-04-30   | 2015-03-31 | UP      |      0.5   |                            0.01 |                   0.32 |              -0.02 |                  0.48 |               0.31 |               0.29 |
|         6 | 2014-04-30   | 2015-03-31 | DOWN    |      0.5   |                            0.1  |                  -1.47 |              -0.02 |                 -1.18 |              -0.95 |              -1.35 |
|         7 | 2015-04-30   | 2016-03-31 | UP      |      0.333 |                            0.06 |                   0.34 |              -0.02 |                  0.48 |               0.29 |               0.34 |
|         7 | 2015-04-30   | 2016-03-31 | DOWN    |      0.667 |                           -0.02 |                  -1.48 |              -0.07 |                 -1.27 |              -0.88 |              -1.45 |
|         8 | 2016-04-30   | 2017-03-31 | UP      |      1     |                            0.05 |                   0.37 |              -0.01 |                  0.46 |               0.3  |               0.38 |
|         8 | 2016-04-30   | 2017-03-31 | DOWN    |      0     |                            0    |                  -1.31 |              -0.06 |                 -1.1  |              -0.78 |              -1.25 |
|         9 | 2017-04-30   | 2018-03-31 | UP      |      0.917 |                            0.02 |                   0.37 |               0.01 |                  0.48 |               0.29 |               0.33 |
|         9 | 2017-04-30   | 2018-03-31 | DOWN    |      0.083 |                           -0.07 |                  -1.35 |              -0.08 |                 -1.22 |              -0.77 |              -1.26 |
|        10 | 2018-04-30   | 2019-03-31 | UP      |      0.75  |                            0.03 |                   0.37 |               0.01 |                  0.48 |               0.29 |               0.32 |
|        10 | 2018-04-30   | 2019-03-31 | DOWN    |      0.25  |                           -0.15 |                  -1.34 |              -0.05 |                 -1.24 |              -0.75 |              -1.29 |
|        11 | 2019-04-30   | 2020-03-31 | UP      |      0.583 |                            0.01 |                   0.37 |               0.02 |                  0.49 |               0.27 |               0.36 |
|        11 | 2019-04-30   | 2020-03-31 | DOWN    |      0.417 |                           -0.17 |                  -1.4  |              -0.07 |                 -1.25 |              -0.74 |              -1.26 |
|        12 | 2020-04-30   | 2021-03-31 | UP      |      0.833 |                           -0.02 |                   0.41 |               0.04 |                  0.55 |               0.28 |               0.38 |
|        12 | 2020-04-30   | 2021-03-31 | DOWN    |      0.167 |                           -0.08 |                  -1.3  |              -0.07 |                 -1.12 |              -0.76 |              -1.19 |
|        13 | 2021-04-30   | 2022-03-31 | UP      |      1     |                           -0.02 |                   0.43 |               0.06 |                  0.56 |               0.25 |               0.39 |
|        13 | 2021-04-30   | 2022-03-31 | DOWN    |      0     |                           -0.12 |                  -1.28 |              -0.06 |                 -1.14 |              -0.77 |              -1.18 |
|        14 | 2022-04-30   | 2023-03-31 | UP      |      0.333 |                            0.14 |                   0.45 |               0.07 |                  0.55 |               0.26 |               0.39 |
|        14 | 2022-04-30   | 2023-03-31 | DOWN    |      0.667 |                           -0.16 |                  -1.26 |              -0.05 |                 -1.17 |              -0.75 |              -1.25 |
|        15 | 2023-04-30   | 2024-03-31 | UP      |      0.583 |                            0.14 |                   0.46 |               0.09 |                  0.55 |               0.24 |               0.43 |
|        15 | 2023-04-30   | 2024-03-31 | DOWN    |      0.417 |                            0.15 |                  -1.2  |               0.02 |                 -1.11 |              -0.71 |              -1.14 |
|        16 | 2024-04-30   | 2025-03-31 | UP      |      0.583 |                            0.13 |                   0.5  |               0.07 |                  0.54 |               0.25 |               0.44 |
|        16 | 2024-04-30   | 2025-03-31 | DOWN    |      0.417 |                            0.24 |                  -1.14 |              -0.06 |                 -1.06 |              -0.68 |              -1.07 |
|        17 | 2025-04-30   | 2026-03-31 | UP      |      0.5   |                            0.2  |                   0.54 |               0.11 |                  0.57 |               0.27 |               0.47 |
|        17 | 2025-04-30   | 2026-03-31 | DOWN    |      0.5   |                            0.22 |                  -1.12 |              -0.04 |                 -1    |              -0.67 |              -1.13 |
|        18 | 2026-04-30   | 2026-11-30 | UP      |      0.5   |                            0.18 |                   0.53 |               0.11 |                  0.61 |               0.28 |               0.51 |
|        18 | 2026-04-30   | 2026-11-30 | DOWN    |      0.5   |                            0.24 |                  -1.03 |              -0.02 |                 -0.94 |              -0.67 |              -1.09 |

## Recession detection lag (growth axis)

Scored against FRED's `growth_recession` only — no market-based recession
proxy exists to score this against the stock-indices ground truth instead.

| model | detection lags (months, per recession) |
|---|---|
| climatology | 0 |
| persistence | 0 |
| rule | 0 |
| logistic | 0 |
| hmm_current | 0 |

# Scored against FRED ground truth (did the economy actually grow/inflate)

## Growth axis

### dev

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   | auc   |   accuracy |   ece |
|:------------|----:|-----------:|:--------------------------------|:------|-----------:|------:|
| climatology |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| persistence |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| rule        |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| logistic    |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| hmm_current |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |

#### Behaviour (dev)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                    0 |                           nan |
| persistence |                    0 |                           nan |
| rule        |                    0 |                           nan |
| logistic    |                    0 |                           nan |
| hmm_current |                    0 |                           nan |

### holdout

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology |  90 |     0.6771 | 0.000 [0.000, 0.000]            | 0.487 |      0.6   | 0.1065 |
| persistence |  90 |     0.4193 | 0.381 [0.204, 0.623]            | 0.793 |      0.856 | 0.0183 |
| rule        |  90 |     0.4758 | 0.297 [0.182, 0.421]            | 0.866 |      0.822 | 0.146  |
| logistic    |  90 |     0.5598 | 0.173 [-0.175, 0.505]           | 0.825 |      0.767 | 0.1202 |
| hmm_current |  90 |     1.4485 | -1.139 [-2.379, -0.145]         | 0.815 |      0.722 | 0.2664 |

#### Behaviour (holdout)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0.4  |                         22.5  |
| persistence |                 1.6  |                          6.92 |
| rule        |                 1.47 |                          7.5  |
| logistic    |                 1.6  |                          6.92 |
| hmm_current |                 1.2  |                          9    |

### all

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology |  90 |     0.6771 | 0.000 [0.000, 0.000]            | 0.487 |      0.6   | 0.1065 |
| persistence |  90 |     0.4193 | 0.381 [0.204, 0.623]            | 0.793 |      0.856 | 0.0183 |
| rule        |  90 |     0.4758 | 0.297 [0.182, 0.421]            | 0.866 |      0.822 | 0.146  |
| logistic    |  90 |     0.5598 | 0.173 [-0.175, 0.505]           | 0.825 |      0.767 | 0.1202 |
| hmm_current |  90 |     1.4485 | -1.139 [-2.379, -0.145]         | 0.815 |      0.722 | 0.2664 |

#### Behaviour (all)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0.4  |                         22.5  |
| persistence |                 1.6  |                          6.92 |
| rule        |                 1.47 |                          7.5  |
| logistic    |                 1.6  |                          6.92 |
| hmm_current |                 1.2  |                          9    |

### Coverage

| model       |   n_months_available |   n_months_in_comparison |
|:------------|---------------------:|-------------------------:|
| climatology |                   93 |                       90 |
| persistence |                   93 |                       90 |
| rule        |                   93 |                       90 |
| logistic    |                   93 |                       90 |
| hmm_current |                   93 |                       90 |

## Inflation axis

### dev

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 105 |     0.696  | 0.000 [0.000, 0.000]            | 0.429 |      0.533 | 0.0079 |
| persistence | 105 |     0.4917 | 0.294 [0.156, 0.401]            | 0.756 |      0.819 | 0.0658 |
| rule        | 105 |     0.527  | 0.243 [0.134, 0.356]            | 0.832 |      0.705 | 0.108  |
| logistic    | 105 |     0.5222 | 0.250 [0.070, 0.395]            | 0.821 |      0.733 | 0.1277 |
| hmm_current | 105 |     1.1702 | -0.681 [-1.745, 0.223]          | 0.853 |      0.762 | 0.2026 |

#### Behaviour (dev)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        105    |
| persistence |                 2.17 |                          5.25 |
| rule        |                 4.46 |                          2.62 |
| logistic    |                 3.31 |                          3.5  |
| hmm_current |                 1.6  |                          7    |

### holdout

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 116 |     0.6917 | 0.000 [0.000, 0.000]            | 0.437 |      0.543 | 0.0037 |
| persistence | 116 |     0.4907 | 0.291 [0.189, 0.409]            | 0.748 |      0.81  | 0.015  |
| rule        | 116 |     0.5179 | 0.251 [0.159, 0.335]            | 0.837 |      0.741 | 0.0877 |
| logistic    | 116 |     0.5309 | 0.233 [-0.001, 0.410]           | 0.816 |      0.75  | 0.0727 |
| hmm_current | 116 |     1.0138 | -0.466 [-1.212, 0.095]          | 0.836 |      0.724 | 0.2247 |

#### Behaviour (holdout)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        116    |
| persistence |                 2.17 |                          5.27 |
| rule        |                 3.1  |                          3.74 |
| logistic    |                 2.69 |                          4.3  |
| hmm_current |                 2.28 |                          5.04 |

### all

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 221 |     0.6938 | 0.000 [0.000, 0.000]            | 0.445 |      0.538 | 0.0057 |
| persistence | 221 |     0.4912 | 0.292 [0.216, 0.381]            | 0.768 |      0.814 | 0.038  |
| rule        | 221 |     0.5222 | 0.247 [0.180, 0.319]            | 0.826 |      0.724 | 0.0721 |
| logistic    | 221 |     0.5268 | 0.241 [0.098, 0.358]            | 0.806 |      0.742 | 0.0517 |
| hmm_current | 221 |     1.0881 | -0.568 [-1.182, -0.010]         | 0.846 |      0.742 | 0.2093 |

#### Behaviour (all)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        221    |
| persistence |                 2.17 |                          5.39 |
| rule        |                 3.75 |                          3.16 |
| logistic    |                 2.99 |                          3.95 |
| hmm_current |                 1.95 |                          5.97 |

### Coverage

| model       |   n_months_available |   n_months_in_comparison |
|:------------|---------------------:|-------------------------:|
| climatology |                  224 |                      221 |
| persistence |                  224 |                      221 |
| rule        |                  224 |                      221 |
| logistic    |                  224 |                      221 |
| hmm_current |                  224 |                      221 |

## Overall (growth + inflation pooled)

### dev

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.696  |  0.2514 | 0.429 |      0.533 |
| persistence |     0.4917 |  0.155  | 0.756 |      0.819 |
| rule        |     0.527  |  0.1778 | 0.832 |      0.705 |
| logistic    |     0.5222 |  0.1767 | 0.821 |      0.733 |
| hmm_current |     1.1702 |  0.2049 | 0.853 |      0.762 |

### holdout

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.6853 |  0.2461 | 0.569 |      0.568 |
| persistence |     0.4595 |  0.1421 | 0.812 |      0.83  |
| rule        |     0.4995 |  0.1635 | 0.858 |      0.777 |
| logistic    |     0.5435 |  0.1725 | 0.827 |      0.757 |
| hmm_current |     1.2037 |  0.2392 | 0.83  |      0.723 |

### all

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.6889 |  0.2479 | 0.543 |      0.556 |
| persistence |     0.4704 |  0.1464 | 0.808 |      0.826 |
| rule        |     0.5088 |  0.1683 | 0.845 |      0.752 |
| logistic    |     0.5363 |  0.1739 | 0.824 |      0.749 |
| hmm_current |     1.1924 |  0.2276 | 0.842 |      0.736 |

## Quadrant-level log loss

| model       |   dev_log_loss |   holdout_log_loss |   all_log_loss |
|:------------|---------------:|-------------------:|---------------:|
| climatology |            nan |             1.3677 |         1.3677 |
| persistence |            nan |             0.9288 |         0.9288 |
| rule        |            nan |             0.9923 |         0.9923 |
| logistic    |            nan |             1.1189 |         1.1189 |
| hmm_current |            nan |             2.3015 |         2.3015 |

## Walk-forward coverage gaps (skipped folds)

None.


# Scored against Stock-indices ground truth, concurrent (did markets move this same month as if it did)

## Growth axis

### dev

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   | auc   |   accuracy |   ece |
|:------------|----:|-----------:|:--------------------------------|:------|-----------:|------:|
| climatology |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| persistence |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| rule        |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| logistic    |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| hmm_current |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |

#### Behaviour (dev)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                    0 |                           nan |
| persistence |                    0 |                           nan |
| rule        |                    0 |                           nan |
| logistic    |                    0 |                           nan |
| hmm_current |                    0 |                           nan |

### holdout

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology |  93 |     0.6731 | 0.000 [0.000, 0.000]            | 0.566 |      0.602 | 0.0382 |
| persistence |  93 |     0.6845 | -0.017 [-0.048, 0.015]          | 0.376 |      0.602 | 0.0866 |
| rule        |  93 |     0.953  | -0.416 [-0.816, -0.133]         | 0.457 |      0.441 | 0.2806 |
| logistic    |  93 |     0.7412 | -0.101 [-0.211, 0.023]          | 0.542 |      0.548 | 0.2119 |
| hmm_current |  93 |     3.7117 | -4.515 [-5.963, -3.267]         | 0.461 |      0.452 | 0.5266 |

#### Behaviour (holdout)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                         93    |
| persistence |                 0    |                         93    |
| rule        |                 1.55 |                          7.15 |
| logistic    |                 2.32 |                          4.89 |
| hmm_current |                 1.29 |                          8.45 |

### all

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology |  93 |     0.6731 | 0.000 [0.000, 0.000]            | 0.566 |      0.602 | 0.0382 |
| persistence |  93 |     0.6845 | -0.017 [-0.048, 0.015]          | 0.376 |      0.602 | 0.0866 |
| rule        |  93 |     0.953  | -0.416 [-0.816, -0.133]         | 0.457 |      0.441 | 0.2806 |
| logistic    |  93 |     0.7412 | -0.101 [-0.211, 0.023]          | 0.542 |      0.548 | 0.2119 |
| hmm_current |  93 |     3.7117 | -4.515 [-5.963, -3.267]         | 0.461 |      0.452 | 0.5266 |

#### Behaviour (all)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                         93    |
| persistence |                 0    |                         93    |
| rule        |                 1.55 |                          7.15 |
| logistic    |                 2.32 |                          4.89 |
| hmm_current |                 1.29 |                          8.45 |

### Coverage

| model       |   n_months_available |   n_months_in_comparison |
|:------------|---------------------:|-------------------------:|
| climatology |                   93 |                       93 |
| persistence |                   93 |                       93 |
| rule        |                   93 |                       93 |
| logistic    |                   93 |                       93 |
| hmm_current |                   93 |                       93 |

## Inflation axis

### dev

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 105 |     0.6927 | 0.000 [0.000, 0.000]            | 0.619 |      0.505 | 0.0602 |
| persistence | 105 |     0.7399 | -0.068 [-0.082, -0.052]         | 0.143 |      0.505 | 0.0679 |
| rule        | 105 |     0.5978 | 0.137 [0.008, 0.267]            | 0.751 |      0.695 | 0.0742 |
| logistic    | 105 |     0.4985 | 0.280 [0.108, 0.408]            | 0.849 |      0.762 | 0.0846 |
| hmm_current | 105 |     1.7771 | -1.565 [-2.461, -0.899]         | 0.749 |      0.657 | 0.2959 |

#### Behaviour (dev)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        105    |
| persistence |                 0    |                        105    |
| rule        |                 4.46 |                          2.62 |
| logistic    |                 4.34 |                          2.69 |
| hmm_current |                 1.6  |                          7    |

### holdout

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 119 |     0.6806 | 0.000 [0.000, 0.000]            | 0.61  |      0.58  | 0.0398 |
| persistence | 119 |     0.6665 | 0.021 [0.009, 0.033]            | 0.8   |      0.58  | 0.0376 |
| rule        | 119 |     0.6908 | -0.015 [-0.172, 0.111]          | 0.65  |      0.655 | 0.1199 |
| logistic    | 119 |     0.4539 | 0.333 [0.179, 0.467]            | 0.886 |      0.807 | 0.0833 |
| hmm_current | 119 |     1.5704 | -1.307 [-2.039, -0.611]         | 0.715 |      0.672 | 0.2942 |

#### Behaviour (holdout)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        119    |
| persistence |                 0    |                        119    |
| rule        |                 3.13 |                          3.72 |
| logistic    |                 5.55 |                          2.12 |
| hmm_current |                 2.32 |                          4.96 |

### all

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 224 |     0.6863 | 0.000 [0.000, 0.000]            | 0.556 |      0.545 | 0.007  |
| persistence | 224 |     0.7009 | -0.021 [-0.038, -0.004]         | 0.441 |      0.545 | 0.0317 |
| rule        | 224 |     0.6472 | 0.057 [-0.044, 0.152]           | 0.7   |      0.674 | 0.0826 |
| logistic    | 224 |     0.4748 | 0.308 [0.194, 0.401]            | 0.862 |      0.786 | 0.0444 |
| hmm_current | 224 |     1.6673 | -1.429 [-2.018, -0.906]         | 0.729 |      0.665 | 0.2875 |

#### Behaviour (all)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        224    |
| persistence |                 0    |                        224    |
| rule        |                 3.75 |                          3.15 |
| logistic    |                 4.98 |                          2.38 |
| hmm_current |                 1.98 |                          5.89 |

### Coverage

| model       |   n_months_available |   n_months_in_comparison |
|:------------|---------------------:|-------------------------:|
| climatology |                  224 |                      224 |
| persistence |                  224 |                      224 |
| rule        |                  224 |                      224 |
| logistic    |                  224 |                      224 |
| hmm_current |                  224 |                      224 |

## Overall (growth + inflation pooled)

### dev

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.6927 |  0.2498 | 0.619 |      0.505 |
| persistence |     0.7399 |  0.2729 | 0.143 |      0.505 |
| rule        |     0.5978 |  0.2057 | 0.751 |      0.695 |
| logistic    |     0.4985 |  0.1616 | 0.849 |      0.762 |
| hmm_current |     1.7771 |  0.3004 | 0.749 |      0.657 |

### holdout

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.6773 |  0.2421 | 0.562 |      0.59  |
| persistence |     0.6744 |  0.2406 | 0.63  |      0.59  |
| rule        |     0.8058 |  0.2794 | 0.558 |      0.561 |
| logistic    |     0.5799 |  0.1975 | 0.761 |      0.693 |
| hmm_current |     2.5097 |  0.3961 | 0.577 |      0.575 |

### all

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.6824 |  0.2447 | 0.561 |      0.562 |
| persistence |     0.6961 |  0.2513 | 0.44  |      0.562 |
| rule        |     0.7369 |  0.255  | 0.623 |      0.606 |
| logistic    |     0.553  |  0.1856 | 0.789 |      0.716 |
| hmm_current |     2.2671 |  0.3644 | 0.628 |      0.603 |

## Quadrant-level log loss

| model       |   dev_log_loss |   holdout_log_loss |   all_log_loss |
|:------------|---------------:|-------------------:|---------------:|
| climatology |            nan |             1.3505 |         1.3505 |
| persistence |            nan |             1.3431 |         1.3431 |
| rule        |            nan |             1.6874 |         1.6874 |
| logistic    |            nan |             1.2172 |         1.2172 |
| hmm_current |            nan |             5.1749 |         5.1749 |

## Walk-forward coverage gaps (skipped folds)

None.


# Scored against Stock-indices ground truth, re-timed for markets' empirical lead over FRED (did markets, ~3 months earlier, anticipate that it did)

## Growth axis

### dev

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   | auc   |   accuracy |   ece |
|:------------|----:|-----------:|:--------------------------------|:------|-----------:|------:|
| climatology |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| persistence |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| rule        |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| logistic    |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |
| hmm_current |   0 |        nan | nan [nan, nan]                  |       |        nan |   nan |

#### Behaviour (dev)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                    0 |                           nan |
| persistence |                    0 |                           nan |
| rule        |                    0 |                           nan |
| logistic    |                    0 |                           nan |
| hmm_current |                    0 |                           nan |

### holdout

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology |  93 |     0.6666 | 0.000 [0.000, 0.000]            | 0.581 |      0.624 | 0.0585 |
| persistence |  93 |     0.7078 | -0.062 [-0.088, -0.033]         | 0.188 |      0.613 | 0.2106 |
| rule        |  93 |     0.8417 | -0.263 [-0.447, -0.083]         | 0.538 |      0.441 | 0.2746 |
| logistic    |  93 |     0.7189 | -0.078 [-0.220, 0.041]          | 0.552 |      0.591 | 0.1392 |
| hmm_current |  93 |     3.6115 | -4.418 [-5.814, -3.092]         | 0.491 |      0.473 | 0.5001 |

#### Behaviour (holdout)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                         93    |
| persistence |                 0.26 |                         31    |
| rule        |                 1.55 |                          7.15 |
| logistic    |                 3.74 |                          3.1  |
| hmm_current |                 1.29 |                          8.45 |

### all

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology |  93 |     0.6666 | 0.000 [0.000, 0.000]            | 0.581 |      0.624 | 0.0585 |
| persistence |  93 |     0.7078 | -0.062 [-0.088, -0.033]         | 0.188 |      0.613 | 0.2106 |
| rule        |  93 |     0.8417 | -0.263 [-0.447, -0.083]         | 0.538 |      0.441 | 0.2746 |
| logistic    |  93 |     0.7189 | -0.078 [-0.220, 0.041]          | 0.552 |      0.591 | 0.1392 |
| hmm_current |  93 |     3.6115 | -4.418 [-5.814, -3.092]         | 0.491 |      0.473 | 0.5001 |

#### Behaviour (all)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                         93    |
| persistence |                 0.26 |                         31    |
| rule        |                 1.55 |                          7.15 |
| logistic    |                 3.74 |                          3.1  |
| hmm_current |                 1.29 |                          8.45 |

### Coverage

| model       |   n_months_available |   n_months_in_comparison |
|:------------|---------------------:|-------------------------:|
| climatology |                   93 |                       93 |
| persistence |                   93 |                       93 |
| rule        |                   93 |                       93 |
| logistic    |                   93 |                       93 |
| hmm_current |                   93 |                       93 |

## Inflation axis

### dev

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 105 |     0.692  | 0.000 [0.000, 0.000]            | 0.646 |      0.495 | 0.0571 |
| persistence | 105 |     0.7229 | -0.045 [-0.058, -0.028]         | 0.24  |      0.486 | 0.1006 |
| rule        | 105 |     0.8555 | -0.236 [-0.424, -0.069]         | 0.471 |      0.476 | 0.2225 |
| logistic    | 105 |     0.7151 | -0.033 [-0.108, 0.027]          | 0.532 |      0.495 | 0.1187 |
| hmm_current | 105 |     2.8816 | -3.164 [-3.891, -2.486]         | 0.555 |      0.514 | 0.4433 |

#### Behaviour (dev)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        105    |
| persistence |                 0.23 |                         35    |
| rule        |                 4.46 |                          2.62 |
| logistic    |                 3.09 |                          3.75 |
| hmm_current |                 1.6  |                          7    |

### holdout

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 119 |     0.6788 | 0.000 [0.000, 0.000]            | 0.613 |      0.597 | 0.0601 |
| persistence | 119 |     0.6613 | 0.026 [0.014, 0.038]            | 0.86  |      0.597 | 0.062  |
| rule        | 119 |     0.745  | -0.098 [-0.226, 0.027]          | 0.541 |      0.471 | 0.2029 |
| logistic    | 119 |     0.6644 | 0.021 [-0.078, 0.124]           | 0.598 |      0.605 | 0.078  |
| hmm_current | 119 |     2.3328 | -2.436 [-3.230, -1.740]         | 0.526 |      0.538 | 0.4131 |

#### Behaviour (holdout)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        119    |
| persistence |                 0    |                        119    |
| rule        |                 3.13 |                          3.72 |
| logistic    |                 3.33 |                          3.5  |
| hmm_current |                 2.32 |                          4.96 |

### all

| model       |   n |   log_loss | skill_vs_climatology [95% CI]   |   auc |   accuracy |    ece |
|:------------|----:|-----------:|:--------------------------------|------:|-----------:|-------:|
| climatology | 224 |     0.685  | 0.000 [0.000, 0.000]            | 0.567 |      0.549 | 0.0051 |
| persistence | 224 |     0.6901 | -0.008 [-0.021, 0.007]          | 0.522 |      0.545 | 0.0191 |
| rule        | 224 |     0.7968 | -0.163 [-0.271, -0.056]         | 0.517 |      0.473 | 0.2032 |
| logistic    | 224 |     0.6882 | -0.005 [-0.069, 0.058]          | 0.576 |      0.554 | 0.0881 |
| hmm_current | 224 |     2.59   | -2.781 [-3.279, -2.274]         | 0.537 |      0.527 | 0.4242 |

#### Behaviour (all)

| model       |   flip_rate_per_year |   mean_regime_duration_months |
|:------------|---------------------:|------------------------------:|
| climatology |                 0    |                        224    |
| persistence |                 0.11 |                         74.67 |
| rule        |                 3.75 |                          3.15 |
| logistic    |                 3.21 |                          3.67 |
| hmm_current |                 1.98 |                          5.89 |

### Coverage

| model       |   n_months_available |   n_months_in_comparison |
|:------------|---------------------:|-------------------------:|
| climatology |                  224 |                      224 |
| persistence |                  224 |                      224 |
| rule        |                  224 |                      224 |
| logistic    |                  224 |                      224 |
| hmm_current |                  224 |                      224 |

## Overall (growth + inflation pooled)

### dev

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.692  |  0.2494 | 0.646 |      0.495 |
| persistence |     0.7229 |  0.2647 | 0.24  |      0.486 |
| rule        |     0.8555 |  0.3087 | 0.471 |      0.476 |
| logistic    |     0.7151 |  0.2586 | 0.532 |      0.495 |
| hmm_current |     2.8816 |  0.4398 | 0.555 |      0.514 |

### holdout

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.6734 |  0.2402 | 0.568 |      0.608 |
| persistence |     0.6817 |  0.2442 | 0.567 |      0.604 |
| rule        |     0.7874 |  0.2836 | 0.529 |      0.458 |
| logistic    |     0.6883 |  0.2457 | 0.576 |      0.599 |
| hmm_current |     2.8937 |  0.4486 | 0.499 |      0.509 |

### all

| model       |   log_loss |   brier |   auc |   accuracy |
|:------------|-----------:|--------:|------:|-----------:|
| climatology |     0.6796 |  0.2433 | 0.576 |      0.571 |
| persistence |     0.6953 |  0.251  | 0.441 |      0.565 |
| rule        |     0.81   |  0.2919 | 0.511 |      0.464 |
| logistic    |     0.6972 |  0.25   | 0.568 |      0.565 |
| hmm_current |     2.8897 |  0.4457 | 0.509 |      0.511 |

## Quadrant-level log loss

| model       |   dev_log_loss |   holdout_log_loss |   all_log_loss |
|:------------|---------------:|-------------------:|---------------:|
| climatology |            nan |             1.3429 |         1.3429 |
| persistence |            nan |             1.3623 |         1.3623 |
| rule        |            nan |             1.6008 |         1.6008 |
| logistic    |            nan |             1.3787 |         1.3787 |
| hmm_current |            nan |             5.9699 |         5.9699 |

## Walk-forward coverage gaps (skipped folds)

None.


