#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/zhangbuzhan/btc_regime_v7_ml
RUN_DIR="$ROOT/artifacts/v3_4_hierarchical_2016_20260809"
mkdir -p "$RUN_DIR"
cd "$ROOT"

"$ROOT/.venv/bin/python" -m ml_v7_classifier.train \
  --bars "$ROOT/outputs/BTCUSD_1d_composite_2015_latest.csv" \
  --labels "$ROOT/outputs/v3_daily_2016_hierarchical_latest.csv" \
  --output-dir "$RUN_DIR" \
  --device cuda \
  --folds 4 \
  --gap-days 5 \
  --label-name "V3.4分层全历史标签" \
  --feature-policy price-only \
  --report-filename V3_4_HIERARCHICAL_BTC_KLINE_REGIME_ML_REPORT.html \
  --model-filename v3_4_regime_classifier.joblib \
  2>&1 | tee "$RUN_DIR/training.log"
