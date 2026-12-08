# BTC K-line regime machine-learning classifier

This module trains a six-class classifier against a versioned historical label set.
It uses only information available at each daily close. The original V7 workflow remains the
default; V3.4 uses the same validation logic with a price-only feature policy.

## Leakage controls

- The first `floor(N * 0.80)` labeled rows are used for training and model selection.
- The remaining rows are held out until the winning configuration is fixed.
- Model selection uses four expanding chronological folds with a five-day gap.
- Imputation, scaling and mutual-information feature selection are fitted inside each fold.
- Features are derived only from trailing price and, when enabled, activity fields.
- Segment statistics and future boundaries are never used as model features.
- EMA/Markov probability smoothing and switch confirmation are causal and tuned only on
  validation folds.
- Decoder selection requires the mean validation predicted/true run ratio to remain between
  `0.50` and `2.00` before Macro F1 ranking, unless no eligible decoder exists.

## GPU run

```bash
python -m ml_v7_classifier.train \
  --bars outputs/BTCUSDT_1d_binance_spot_latest.csv \
  --labels outputs/v7_daily_2021_latest.csv \
  --output-dir artifacts/v7_gpu_run \
  --device cuda
```

The output directory contains:

- `V7_BTC_KLINE_REGIME_ML_REPORT.html`: offline HTML report;
- `V7_ML_BEGINNER_GUIDE.html`: novice-friendly explanation of the real experiment;
- `v7_regime_classifier.joblib`: fitted preprocessing and model artifact;
- `experiment_results.csv`: best causal smoothing result for every model/feature configuration;
- `smoothing_grid_results.csv`: all EMA and confirmation-period validation results;
- `test_predictions.csv`: date-level predictions on the final 20%;
- per-class, quarterly and confusion-matrix CSV files;
- `run_metadata.json`: data split, package versions, GPU evidence and reproduction metadata.

## Inference

```bash
python -m ml_v7_classifier.predict \
  --model artifacts/v7_gpu_full_20260809/v7_regime_classifier.joblib \
  --bars outputs/BTCUSDT_1d_binance_spot_latest.csv \
  --start-date 2026-01-01 \
  --output artifacts/v7_gpu_full_20260809/inference_2026.csv
```

The result contains the final state, its confidence and all six class probabilities for every
requested date. The command rebuilds the same trailing feature set stored in the model artifact.

## V3.4 hierarchical-label GPU run

The 2016-to-present V3.4 run excludes activity features because Coinbase and Binance do not share
one consistent trade-count definition:

```bash
python -m ml_v7_classifier.train \
  --bars outputs/BTCUSD_1d_composite_2015_latest.csv \
  --labels outputs/v3_daily_2016_hierarchical_latest.csv \
  --output-dir artifacts/v3_4_hierarchical_2016_20260809 \
  --device cuda \
  --label-name "V3.4 hierarchical full-history labels" \
  --feature-policy price-only \
  --report-filename V3_4_HIERARCHICAL_BTC_KLINE_REGIME_ML_REPORT.html \
  --model-filename v3_4_regime_classifier.joblib
```

The exact server command used for the delivered run is stored in
`scripts/run_v3_4_gpu_training.sh`.

## V7.6 enhanced-feature run

The enhanced V7 grid preserves the legacy feature baselines and adds strictly trailing visual
path, width-context, ADX/DMI and six prototype-score features:

```bash
python -m ml_v7_classifier.train \
  --bars outputs/BTCUSDT_1d_binance_spot_latest.csv \
  --labels outputs/v7_daily_2021_latest.csv \
  --output-dir ml_v7_classifier/artifacts/v7_enhanced_full_20260810 \
  --device cuda \
  --label-name "V7.6 human visual labels (enhanced-feature experiment)" \
  --feature-policy v7-enhanced \
  --report-filename V7_ENHANCED_ML_REPORT.html \
  --model-filename v7_enhanced_regime_classifier.joblib
```

Build the V3.4 versus V7.6 training and suitability comparison from the recorded artifacts:

```bash
python -m ml_v7_classifier.build_v3_v7_comparison_report
```

The default output is `artifacts/V3_V7_TRAINING_COMPARISON_20260810.html`.

## Beginner guides

The V7 guide is generated from the independent V7 experiment directory:

```bash
python -m ml_v7_classifier.build_beginner_guide \
  --run-dir artifacts/v7_gpu_full_20260809 \
  --output artifacts/v7_gpu_full_20260809/V7_ML_BEGINNER_GUIDE.html
```

The guide reads the recorded metrics, model comparisons, class results, confusion matrix and
feature importance from that run. It does not contain manually copied scores.

The V3.4 guide has a separate generator and explicitly identifies V3.4 as the full-history
algorithmic label target. It does not read V7 labels or V7 metrics:

```bash
python -m ml_v7_classifier.build_v3_beginner_guide
```

The default output is
`artifacts/v3_4_hierarchical_2016_20260809/V3_4_ML_BEGINNER_GUIDE.html`.

## V7 direction-first hierarchical run

V7.7 uses the 2016-to-present composite price history and trains four coordinated models:
one `UP/RANGE/DOWN` direction model plus one binary subtype model inside each direction.
Their probabilities are multiplied into the final six-state distribution before the causal
decoder is applied.

```bash
python -m ml_v7_classifier.train_hierarchical \
  --bars outputs/BTCUSD_1d_composite_2015_latest.csv \
  --labels outputs/v7_daily_2016_latest.csv \
  --output-dir ml_v7_classifier/artifacts/v7_hierarchical_2016_full_20260810
```

The model artifact is compatible with `ml_v7_classifier.predict`; `layer_metrics.csv` records
the independent direction and subtype results, while the regular prediction and confusion files
describe the composed six-state output.

## V3 versus V7 hierarchical comparison

Build the final comparison from the recorded V3 run, the fair V7 flat baseline and the V7
direction-first run:

```bash
python -m ml_v7_classifier.build_v3_v7_hierarchical_comparison
```

The default output is
`artifacts/V3_V7_HIERARCHICAL_COMPARISON_20260810.html`. The report keeps the flat and
hierarchical V7 results on the same 2016-to-2026 labels and exact chronological split, so their
held-out metrics are directly comparable.
