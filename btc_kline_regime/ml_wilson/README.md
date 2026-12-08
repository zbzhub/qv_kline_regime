# BTCUSDT K-line Regime Prediction

End-to-end, leakage-aware regime classification for the V7.7 BTCUSDT daily labels.

## Design

- Downloads official Binance Spot daily klines from `data-api.binance.vision`.
- Uses only information available at the UTC daily close.
- Excludes manual confidence, rationale, future segment end/duration, and true-label lags.
- Treats `segment_id` as a split/group key, never as a model input.
- Compares direct six-class and hierarchical direction/subtype classifiers.
- Adds price-feature lags, causal exponential smoothing, and state-change features.
- Tests objective OHLC path-structure features, but retains them only if validation improves.
- Tunes causal probability smoothing and switch hysteresis on validation folds only.
- Keeps the last 17 label segments as a locked test set.

Binance BTCUSDT starts on 2017-08-17. V7.7 labels before that date cannot be trained with pure Binance data and are reported as uncovered instead of being silently filled from another venue.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python run_pipeline.py \
  --labels input/BTCUSDT_V7_KLINE_REGIME_2016_20260807.csv \
  --end-date 2026-08-07
```

To calculate features without training a model:

```bash
.venv/bin/python build_feature_matrix.py
```

The implementation is in `src/kline_regime/features.py`; see
`PACKAGE_CONTENTS.md` for the source-package map.

Outputs are written under `artifacts/latest/`:

- downloaded Binance OHLCV
- feature matrix and feature manifest
- validation experiment table
- locked-test predictions and class metrics
- serialized best model and decoder settings
- a full-data production model for future completed candles
- a Markdown model report

`best_regime_model.joblib` is the validation-selected evaluation model. After the
test period is scored, the models are refitted on every available labeled row.

- `production_regime_model.joblib`: default accuracy-oriented profile.
- `production_balanced_regime_model.joblib`: more regularized profile with better
  raw recognition of rare down regimes, but lower locked-period accuracy.

## Predict the latest completed candle

```bash
.venv/bin/python predict_latest.py
```

The command refreshes the Binance cache through yesterday's completed UTC candle
and writes `artifacts/latest/predictions/latest_regime_predictions.csv`. The
reported probability is a model score, not the removed manual visual confidence
field and not a calibrated trading probability.

## Stable delayed-confirmation evaluation

The Stable experiment retrains the Wilson accuracy-oriented recipe on
`quant_btc_kline_regime_stable` labels. A target day `D` evaluated with an
`n`-day observation window uses features through `D+n-1`; samples whose
observation crosses a train, validation, or test boundary are purged.

```powershell
..\.venv\Scripts\python.exe run_stable_delay_experiment.py `
  --snapshot path\to\stable_snapshot.json `
  --output-dir artifacts\stable_delay_20260811\5d `
  --observation-days 5
```

After running the 1, 2, 3, 5, and 7-day windows, build the aligned comparison:

```powershell
..\.venv\Scripts\python.exe compare_stable_delay_reports.py `
  --input-dir artifacts\stable_delay_20260811 `
  --snapshot path\to\stable_snapshot.json `
  --output artifacts\stable_delay_20260811\WILSON_DELAY_COMPARISON_REPORT.html
```

The comparison recomputes every metric on the intersection of test target dates.
Its primary metric remains fixed-six Macro F1, including zero for classes absent
from the locked test period.

## Evaluation rules

Primary metric: six-class Macro F1. Also inspect accuracy, balanced accuracy, every class F1, predicted/true segment-count ratio, and switch count.

The test period starts at the beginning of the label segment containing 2025-06-25. This prevents the same hindsight-labeled block from crossing the train/test boundary.

## Current result

The validation-selected model is a hierarchical Extra Trees classifier using
177 causal core, lag, and smoothed features. On the untouched complete-segment
test period (2025-05-14 through 2026-08-07), the causal decoder reaches 42.4%
accuracy and 28.4% six-class Macro F1. On the exact report-comparison window from
2025-06-25, it reaches 41.8% accuracy and 28.8% Macro F1, versus 32.8% and 21.8%
in the supplied earlier report.

The main remaining failure is distinguishing `UNILATERAL_DOWN` from
`CHOPPY_DOWN`. The locked test also contains no `UNILATERAL_UP` samples, so it
cannot measure that class. These scores are research results and are not yet
strong enough to drive live position switching.

See `artifacts/latest/reports/OPTIMIZATION_REPORT.md` for the feature-selection,
XGBoost, cascade, transition-filter, ensemble, long-horizon, and Binance 4h
intraday experiments that were tested and rejected or retained.
