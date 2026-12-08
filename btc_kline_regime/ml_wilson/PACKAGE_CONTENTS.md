# Package contents

This project includes the complete feature-generation implementation. The model
artifacts alone are not sufficient to reproduce features, so use the source or
complete package rather than the older `artifacts/latest.zip` file.

## Feature code

- `src/kline_regime/features.py`
  - `build_features`: daily OHLC, lag, smoothing, trend, range, volatility,
    structure, activity, and optional intraday feature orchestration.
  - `_build_intraday_daily_features`: aggregates six completed Binance 4h bars
    into causal UTC-daily path and activity features.
- `src/kline_regime/data.py`
  - Binance download, pagination, cache handling, and OHLCV validation.
- `build_feature_matrix.py`
  - standalone command for rebuilding the feature matrix without training.
- `src/kline_regime/modeling.py`
  - weighting, feature selection, classifiers, hierarchical/cascade models, and
    causal decoders.
- `src/kline_regime/pipeline.py`
  - complete training, time split, evaluation, serialization, and reporting.

## Rebuild production daily features

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python build_feature_matrix.py
```

To include the experimental Binance 4h feature group:

```bash
.venv/bin/python build_feature_matrix.py \
  --intraday-ohlcv artifacts/latest/data/BTCUSDT_4h_ohlcv.csv \
  --output artifacts/rebuilt/features_daily_plus_4h.csv.gz
```

The production model uses the daily-only 177-feature candidate set. The 4h
features are included for reproducibility but were rejected by validation.
