# Kronos BTC Regime Classifier

This module adapts the frozen `Kronos-small` representation to classify the current completed
BTCUSDT daily candle into the six states stored in
`public.quant_btc_kline_regime_stable`.

## Leakage controls

- Same-day mode uses the target date and its preceding 239 completed daily candles.
- Delayed mode maps target day D to observation day D+n-1 and never uses data after that date.
- The Kronos backbone and tokenizer are revision-pinned and frozen.
- Train, validation, and locked test boundaries must coincide with complete label segments.
- Classifier and causal decoder parameters are selected on validation only.
- The locked test period is scored once and is not used to refit the evaluation model.

## Environment

Use the dedicated conda environment required by this repository:

```bash
conda activate kronos
pip install -r requirements-regime-classifier.txt
```

Install a CUDA-enabled PyTorch wheel appropriate for the target GPU host before running a GPU
experiment. The repository's normal requirement is PyTorch 2.x. A compatibility path is retained
for the existing PyTorch 1.13 CUDA test host; new deployments should use PyTorch 2.x.

## Run from PostgreSQL

The database password is read only from the environment variable named by the TOML config.

```bash
export KLINE_REGIME_DB_PASSWORD='...'
python -m regime_classifier.run_experiment \
  --database-config ../runtime/config/database.toml \
  --output-dir outputs/regime_classifier/latest \
  --observation-days 2 \
  --device cuda
```

For a read-only snapshot exported by the stable annotation service:

```bash
python -m regime_classifier.run_experiment \
  --snapshot outputs/regime_classifier/stable_snapshot.json \
  --output-dir outputs/regime_classifier/latest \
  --device cuda
```

Air-gapped servers can additionally provide `--model-path` and `--tokenizer-path`, each pointing
to a directory containing the pinned `config.json` and `model.safetensors` files.

The output directory contains the locked-test predictions, metrics JSON, cached frozen Kronos
embeddings, serialized evaluation model, and a standalone HTML report.

`--observation-days 2` classifies D only after D+1 is complete. Values `3`, `5`, and `7` wait
through D+2, D+4, and D+6. Targets at the end of the dataset without a complete observation
window are intentionally omitted. Delayed samples that would cross a train, validation, or test
boundary are purged.

## Classify the latest stable-table candle

```bash
python -m regime_classifier.predict_current \
  --database-config ../runtime/config/database.toml \
  --bundle outputs/regime_classifier/latest/evaluation_model.joblib \
  --cache outputs/regime_classifier/latest/current_embeddings.npz \
  --device cuda
```

The command accepts a newly inserted row with a null `regime_state`; labels are never model inputs.

## Compare confirmation windows

After running experiments into `1d`, `2d`, `3d`, `5d`, and `7d` subdirectories:

```bash
python -m regime_classifier.compare_delay_reports \
  --runs-root outputs/regime_classifier/delay_confirmation \
  --days 1 2 3 5 7 \
  --output outputs/regime_classifier/delay_confirmation/KRONOS_DELAY_COMPARISON_REPORT.html
```

The comparison aligns every run to the same target-date intersection before calculating metrics
and also writes adjacent JSON and CSV summaries.
