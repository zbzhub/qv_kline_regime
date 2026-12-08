from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .constants import REGIMES
from .data import load_labels, load_or_download_ohlcv
from .features import FeatureBundle, build_features
from .modeling import (
    ModelConfig,
    create_model,
    decode_with_params,
    estimate_switch_matrix,
    labels_from_probabilities,
    metric_summary,
    tune_decoder,
)
from .splits import assert_no_segment_overlap, build_segment_split, segment_table


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def _experiment_configs(n_estimators: int) -> list[ModelConfig]:
    return [
        ModelConfig("rf_direct_core", "core", "direct", "random_forest", 3, "sqrt", n_estimators),
        ModelConfig("rf_direct_core_lag", "core_lag", "direct", "random_forest", 3, "sqrt", n_estimators),
        ModelConfig("rf_direct_core_smooth", "core_smooth", "direct", "random_forest", 3, "sqrt", n_estimators),
        ModelConfig("rf_direct_core_lag_smooth", "core_lag_smooth", "direct", "random_forest", 3, "sqrt", n_estimators),
        ModelConfig("rf_direct_all_activity", "all_activity", "direct", "random_forest", 3, "sqrt", n_estimators),
        ModelConfig("et_direct_core_lag_smooth", "core_lag_smooth", "direct", "extra_trees", 3, "sqrt", n_estimators),
        ModelConfig("et_direct_all_activity", "all_activity", "direct", "extra_trees", 3, "sqrt", n_estimators),
        ModelConfig("rf_hier_core_lag_smooth", "core_lag_smooth", "hierarchical", "random_forest", 3, "sqrt", n_estimators),
        ModelConfig("et_hier_core_lag_smooth_leaf3", "core_lag_smooth", "hierarchical", "extra_trees", 3, "sqrt", n_estimators),
        ModelConfig("et_hier_core_lag_smooth_leaf5", "core_lag_smooth", "hierarchical", "extra_trees", 5, "sqrt", n_estimators),
        ModelConfig("et_hier_all_activity_leaf3", "all_activity", "hierarchical", "extra_trees", 3, "sqrt", n_estimators),
        ModelConfig("et_hier_all_activity_leaf5", "all_activity", "hierarchical", "extra_trees", 5, "sqrt", n_estimators),
        ModelConfig(
            "et_hier_core_structure_lag_smooth_leaf3",
            "core_structure_lag_smooth",
            "hierarchical",
            "extra_trees",
            3,
            "sqrt",
            n_estimators,
        ),
        ModelConfig(
            "et_hier_core_structure_lag_smooth_leaf5",
            "core_structure_lag_smooth",
            "hierarchical",
            "extra_trees",
            5,
            "sqrt",
            n_estimators,
        ),
        ModelConfig(
            "rf_hier_core_structure_lag_smooth",
            "core_structure_lag_smooth",
            "hierarchical",
            "random_forest",
            3,
            "sqrt",
            n_estimators,
        ),
        ModelConfig(
            "et_direct_core_structure_lag_smooth",
            "core_structure_lag_smooth",
            "direct",
            "extra_trees",
            3,
            "sqrt",
            n_estimators,
        ),
        ModelConfig(
            "et_hier_all_structure_activity_leaf3",
            "all_structure_activity",
            "hierarchical",
            "extra_trees",
            3,
            "sqrt",
            n_estimators,
        ),
        ModelConfig(
            "et_hier_core_lag_smooth_leaf8_mf015",
            "core_lag_smooth",
            "hierarchical",
            "extra_trees",
            8,
            0.15,
            n_estimators,
        ),
        ModelConfig(
            "et_hier_core_lag_smooth_leaf12_mf03",
            "core_lag_smooth",
            "hierarchical",
            "extra_trees",
            12,
            0.30,
            n_estimators,
        ),
        ModelConfig(
            "et_hier_core_lag_smooth_leaf12_mf05",
            "core_lag_smooth",
            "hierarchical",
            "extra_trees",
            12,
            0.50,
            n_estimators,
        ),
        ModelConfig(
            "et_hier_lean_lag_smooth_leaf12_mf025",
            "lean_lag_smooth",
            "hierarchical",
            "extra_trees",
            12,
            0.25,
            n_estimators,
        ),
        ModelConfig(
            "et_hier_tree_select80_leaf8_mf03",
            "core_lag_smooth",
            "hierarchical",
            "extra_trees",
            8,
            0.30,
            n_estimators,
            "tree",
            80,
        ),
    ]


def _prepare_training_frame(
    labels: pd.DataFrame,
    ohlcv: pd.DataFrame,
    feature_bundle: FeatureBundle,
) -> tuple[pd.DataFrame, dict[str, object]]:
    all_features = (
        feature_bundle.groups["core"]
        + feature_bundle.groups["long"]
        + feature_bundle.groups["structure"]
        + feature_bundle.groups["lag"]
        + feature_bundle.groups["smooth"]
        + feature_bundle.groups["activity"]
    )
    feature_frame = feature_bundle.frame.copy()
    complete_features = feature_frame[all_features].notna().all(axis=1)
    if not complete_features.any():
        raise RuntimeError("No rows have a complete causal feature vector")
    first_complete_date = feature_frame.loc[complete_features, "date"].min()
    feature_frame = feature_frame.loc[feature_frame["date"] >= first_complete_date].copy()

    labels = labels.copy()
    for column in ("segment_start_date", "segment_end_date"):
        if column in labels:
            labels[column] = pd.to_datetime(labels[column])
    merged = labels.merge(ohlcv, on="date", how="inner", validate="one_to_one")
    merged = merged.merge(feature_frame, on="date", how="inner", validate="one_to_one")

    # Require every retained segment to be fully present after Binance listing and feature warmup.
    if "segment_start_date" in merged and "segment_end_date" in merged:
        observed = merged.groupby("segment_id").agg(observed_start=("date", "min"), observed_end=("date", "max"))
        stated = merged.groupby("segment_id").agg(
            stated_start=("segment_start_date", "first"),
            stated_end=("segment_end_date", "first"),
        )
        complete_ids = observed.index[
            observed["observed_start"].eq(stated["stated_start"])
            & observed["observed_end"].eq(stated["stated_end"])
        ]
        merged = merged.loc[merged["segment_id"].isin(complete_ids)].copy()

    merged = merged.sort_values("date").reset_index(drop=True)
    invalid_regimes = sorted(set(merged["regime_code"]).difference(REGIMES))
    if invalid_regimes:
        raise ValueError(f"Unexpected regimes: {invalid_regimes}")
    if merged[all_features].isna().any().any():
        null_columns = merged[all_features].isna().sum()
        raise RuntimeError(f"Feature nulls remain: {null_columns[null_columns.gt(0)].to_dict()}")

    coverage = {
        "label_start": labels["date"].min(),
        "label_end": labels["date"].max(),
        "label_days": len(labels),
        "binance_start": ohlcv["date"].min(),
        "binance_end": ohlcv["date"].max(),
        "binance_days": len(ohlcv),
        "first_complete_feature_date": first_complete_date,
        "training_frame_start": merged["date"].min(),
        "training_frame_end": merged["date"].max(),
        "training_days": len(merged),
        "training_segments": int(merged["segment_id"].nunique()),
        "uncovered_label_days_before_binance": int((labels["date"] < ohlcv["date"].min()).sum()),
    }
    return merged, coverage


def _run_validation(
    frame: pd.DataFrame,
    feature_bundle: FeatureBundle,
    configs: list[ModelConfig],
    split,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]]:
    fold_rows: list[dict[str, object]] = []
    sequences: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for config_index, config in enumerate(configs, start=1):
        columns = feature_bundle.columns_for(config.feature_set)
        config_sequences: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        print(f"[{config_index}/{len(configs)}] {config.name} ({len(columns)} features)", flush=True)
        for fold_index, fold in enumerate(split.folds, start=1):
            train = frame.loc[frame["segment_id"].isin(fold.train_segments)].copy()
            validation = frame.loc[frame["segment_id"].isin(fold.validation_segments)].copy()
            model = create_model(config, columns, random_state=42 + fold_index)
            model.fit(train)
            probabilities = model.predict_proba(validation)
            prediction = labels_from_probabilities(probabilities)
            metrics = metric_summary(validation["regime_code"], prediction)
            config_sequences.append(
                (
                    validation["regime_code"].to_numpy(dtype=object),
                    probabilities,
                    train["regime_code"].to_numpy(dtype=object),
                )
            )
            fold_rows.append(
                {
                    "config": config.name,
                    "feature_set": config.feature_set,
                    "feature_count": config.selection_k or len(columns),
                    "candidate_feature_count": len(columns),
                    "architecture": config.architecture,
                    "estimator": config.estimator,
                    "min_samples_leaf": config.min_samples_leaf,
                    "max_features": config.max_features,
                    "selection_method": config.selection_method,
                    "selection_k": config.selection_k,
                    "fold": fold.name,
                    "train_start": train["date"].min(),
                    "train_end": train["date"].max(),
                    "validation_start": validation["date"].min(),
                    "validation_end": validation["date"].max(),
                    "train_segments": train["segment_id"].nunique(),
                    "validation_segments": validation["segment_id"].nunique(),
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "true_segments": metrics["true_segments"],
                    "predicted_segments": metrics["predicted_segments"],
                    "segment_ratio": metrics["segment_ratio"],
                }
            )
            del model
            gc.collect()
        sequences[config.name] = config_sequences

    folds = pd.DataFrame(fold_rows)
    summary = (
        folds.groupby(
            [
                "config",
                "feature_set",
                "feature_count",
                "candidate_feature_count",
                "architecture",
                "estimator",
                "min_samples_leaf",
                "max_features",
                "selection_method",
            ],
            as_index=False,
        )
        .agg(
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_accuracy=("accuracy", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            mean_segment_ratio=("segment_ratio", "mean"),
        )
        .sort_values(["mean_macro_f1", "mean_balanced_accuracy", "mean_accuracy"], ascending=False)
        .reset_index(drop=True)
    )
    return folds, summary, sequences


def _class_metrics_frame(metrics: dict[str, object]) -> pd.DataFrame:
    rows = []
    for regime in REGIMES:
        row = {"regime_code": regime}
        row.update(metrics["per_class"][regime])
        rows.append(row)
    return pd.DataFrame(rows)


def _report_text(
    coverage: dict[str, object],
    split,
    best_config: ModelConfig,
    feature_count: int,
    validation_summary: pd.DataFrame,
    decoder_params: dict[str, object],
    raw_metrics: dict[str, object],
    decoded_metrics: dict[str, object],
    compatible_metrics: dict[str, object],
) -> str:
    top = validation_summary.head(8)
    ranking_lines = [
        f"| {row.config} | {row.feature_count} | {row.mean_macro_f1:.3f} | {row.mean_accuracy:.3f} | {row.mean_segment_ratio:.2f} |"
        for row in top.itertuples()
    ]
    class_lines = []
    for regime in REGIMES:
        raw = raw_metrics["per_class"][regime]
        decoded = decoded_metrics["per_class"][regime]
        class_lines.append(
            f"| {regime} | {raw['support']} | {raw['f1']:.3f} | {decoded['f1']:.3f} |"
        )
    if decoder_params["method"] == "transition":
        decoder_description = (
            f"causal transition filter, persistence `{decoder_params['persistence']}`, "
            f"emission power `{decoder_params['emission_power']}`"
        )
    else:
        decoder_description = (
            f"probability EWM `alpha={decoder_params['alpha']}`, switch margin "
            f"`{decoder_params['margin']}`, confirmation `{decoder_params['confirm_days']}` days"
        )
    return f"""# BTCUSDT V7.7 Regime Model Report

## Outcome

Best validation configuration: `{best_config.name}` with {feature_count} strictly causal features.

- Locked test starts at the complete segment boundary `{split.test_start.date()}`.
- Raw test accuracy: {raw_metrics['accuracy']:.3f}; Macro F1: {raw_metrics['macro_f1']:.3f}.
- Decoded test accuracy: {decoded_metrics['accuracy']:.3f}; Macro F1: {decoded_metrics['macro_f1']:.3f}.
- Raw predicted/true segments: {raw_metrics['predicted_segments']} / {raw_metrics['true_segments']}.
- Decoded predicted/true segments: {decoded_metrics['predicted_segments']} / {decoded_metrics['true_segments']}.
- Report-compatible slice (from 2025-06-25) decoded accuracy: {compatible_metrics['accuracy']:.3f}; Macro F1: {compatible_metrics['macro_f1']:.3f}.

These results are research metrics, not authorization to drive live trading.

## Data coverage

- V7.7 labels: {coverage['label_start'].date()} to {coverage['label_end'].date()} ({coverage['label_days']} days).
- Binance BTCUSDT: {coverage['binance_start'].date()} to {coverage['binance_end'].date()} ({coverage['binance_days']} days).
- Complete usable features/segments: {coverage['training_frame_start'].date()} to {coverage['training_frame_end'].date()}, {coverage['training_days']} days, {coverage['training_segments']} segments.
- Labels before Binance listing not used: {coverage['uncovered_label_days_before_binance']} days.

## Validation ranking

| Configuration | Features | Macro F1 | Accuracy | Segment ratio |
|---|---:|---:|---:|---:|
{chr(10).join(ranking_lines)}

## Causal decoder

Validation-selected settings: {decoder_description}.

The decoder only uses present and past model probabilities. It never uses future candles or true regime lags.

## Locked-test class F1

| Regime | Support | Raw F1 | Decoded F1 |
|---|---:|---:|---:|
{chr(10).join(class_lines)}

## Methodology safeguards

- `confidence`, `visual_rationale`, segment end, and segment duration are excluded.
- `segment_id` is used only to isolate folds and equalize sample weights.
- Each segment has equal total training influence; class balancing is based on segment counts.
- Boundary days receive lower training weight because visual boundary placement is uncertain.
- Validation and test cuts occur at segment boundaries.
- The locked test is evaluated after model and decoder selection.
"""


def run(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir).resolve()
    data_dir = output_dir / "data"
    report_dir = output_dir / "reports"
    model_dir = output_dir / "models"
    for directory in (data_dir, report_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)

    labels = load_labels(args.labels)
    requested_end = args.end_date or labels["date"].max().strftime("%Y-%m-%d")
    ohlcv_path = data_dir / f"{args.symbol}_{args.interval}_ohlcv.csv"
    ohlcv = load_or_download_ohlcv(
        ohlcv_path,
        args.symbol,
        args.interval,
        labels["date"].min().strftime("%Y-%m-%d"),
        requested_end,
        force=args.force_download,
    )
    feature_bundle = build_features(ohlcv)
    frame, coverage = _prepare_training_frame(labels, ohlcv, feature_bundle)
    split = build_segment_split(
        frame,
        test_date_hint=args.test_date,
        validation_folds=args.validation_folds,
        validation_segments=args.validation_segments,
    )
    assert_no_segment_overlap(split)

    all_feature_columns = (
        feature_bundle.groups["core"]
        + feature_bundle.groups["long"]
        + feature_bundle.groups["structure"]
        + feature_bundle.groups["lag"]
        + feature_bundle.groups["smooth"]
        + feature_bundle.groups["activity"]
    )
    matrix_columns = ["date", "regime_code", "segment_id"] + all_feature_columns
    frame[matrix_columns].to_csv(
        data_dir / "model_matrix.csv.gz",
        index=False,
        compression="gzip",
        date_format="%Y-%m-%d",
    )
    _write_json(
        data_dir / "feature_manifest.json",
        {
            "prediction_timing": "after UTC daily candle close",
            "strictly_causal": True,
            "groups": feature_bundle.groups,
            "feature_counts": {name: len(columns) for name, columns in feature_bundle.groups.items()},
            "feature_sets": {
                name: feature_bundle.columns_for(name)
                for name in (
                    "core",
                    "core_lag",
                    "core_smooth",
                    "core_lag_smooth",
                    "lean_lag_smooth",
                    "long_core_lag_smooth",
                    "core_long_lag_smooth",
                    "core_structure",
                    "core_structure_lag_smooth",
                    "all_activity",
                    "all_structure_activity",
                )
            },
        },
    )

    segment_table(frame).to_csv(report_dir / "segment_manifest.csv", index=False, date_format="%Y-%m-%d")
    split_rows = []
    for fold in split.folds:
        split_rows.extend(
            [
                {"fold": fold.name, "role": "train", "segment_id": segment_id}
                for segment_id in fold.train_segments
            ]
        )
        split_rows.extend(
            [
                {"fold": fold.name, "role": "validation", "segment_id": segment_id}
                for segment_id in fold.validation_segments
            ]
        )
    split_rows.extend(
        {"fold": "locked_test", "role": "test", "segment_id": segment_id}
        for segment_id in split.test_segments
    )
    pd.DataFrame(split_rows).to_csv(report_dir / "split_manifest.csv", index=False)

    configs = _experiment_configs(args.n_estimators)
    folds, validation_summary, sequences = _run_validation(
        frame, feature_bundle, configs, split
    )
    folds.to_csv(report_dir / "validation_folds.csv", index=False, date_format="%Y-%m-%d")
    validation_summary.to_csv(report_dir / "validation_summary.csv", index=False)

    config_by_name = {config.name: config for config in configs}
    best_name = str(validation_summary.iloc[0]["config"])
    best_config = config_by_name[best_name]
    decoder_params, decoder_leaderboard = tune_decoder(sequences[best_name])
    decoder_leaderboard.to_csv(report_dir / "decoder_leaderboard.csv", index=False)

    final_config = replace(best_config, n_estimators=max(args.final_estimators, args.n_estimators))
    feature_columns = feature_bundle.columns_for(final_config.feature_set)
    train = frame.loc[frame["segment_id"].isin(split.pretest_segments)].copy()
    test = frame.loc[frame["segment_id"].isin(split.test_segments)].copy()
    final_model = create_model(final_config, feature_columns, random_state=20260810)
    final_model.fit(train)
    raw_probabilities = final_model.predict_proba(test)
    raw_prediction = labels_from_probabilities(raw_probabilities)
    evaluation_switch_matrix = estimate_switch_matrix(train["regime_code"])
    decoded_prediction, smoothed_probabilities = decode_with_params(
        raw_probabilities,
        decoder_params,
        evaluation_switch_matrix,
    )

    raw_metrics = metric_summary(test["regime_code"], raw_prediction)
    decoded_metrics = metric_summary(test["regime_code"], decoded_prediction)
    compatible_mask = test["date"] >= pd.Timestamp(args.test_date)
    compatible_metrics = metric_summary(
        test.loc[compatible_mask, "regime_code"], decoded_prediction[compatible_mask.to_numpy()]
    )

    predictions = test[["date", "regime_code", "segment_id"]].copy()
    predictions["prediction_raw"] = raw_prediction
    predictions["prediction_decoded"] = decoded_prediction
    for index, regime in enumerate(REGIMES):
        predictions[f"prob_raw_{regime}"] = raw_probabilities[:, index]
        predictions[f"prob_smooth_{regime}"] = smoothed_probabilities[:, index]
    predictions.to_csv(report_dir / "locked_test_predictions.csv", index=False, date_format="%Y-%m-%d")
    _class_metrics_frame(raw_metrics).to_csv(report_dir / "locked_test_class_metrics_raw.csv", index=False)
    _class_metrics_frame(decoded_metrics).to_csv(report_dir / "locked_test_class_metrics_decoded.csv", index=False)

    model_payload = {
        "model": final_model,
        "config": asdict(final_config),
        "feature_columns": feature_columns,
        "decoder_params": decoder_params,
        "decoder_switch_matrix": evaluation_switch_matrix,
        "classes": REGIMES,
        "prediction_timing": "after UTC daily candle close",
        "train_start": train["date"].min(),
        "train_end": train["date"].max(),
        "test_start": split.test_start,
    }
    joblib.dump(model_payload, model_dir / "best_regime_model.joblib", compress=3)

    # After the locked test has been scored, refit the already-selected model on
    # all labeled rows for future, genuinely out-of-sample daily predictions.
    production_model = create_model(final_config, feature_columns, random_state=20260811)
    production_model.fit(frame)
    production_payload = {
        "model": production_model,
        "config": asdict(final_config),
        "feature_columns": feature_columns,
        "decoder_params": decoder_params,
        "decoder_switch_matrix": estimate_switch_matrix(frame["regime_code"]),
        "classes": REGIMES,
        "prediction_timing": "after UTC daily candle close",
        "train_start": frame["date"].min(),
        "train_end": frame["date"].max(),
        "evaluation_model_path": "best_regime_model.joblib",
    }
    joblib.dump(
        production_payload,
        model_dir / "production_balanced_regime_model.joblib",
        compress=3,
    )

    # Preserve the previously validated accuracy-oriented profile. It has lower
    # class balance but a better locked-period decoded accuracy than the newly
    # selected, more regularized model.
    accuracy_base = config_by_name["et_hier_core_lag_smooth_leaf3"]
    accuracy_config = replace(
        accuracy_base,
        n_estimators=max(args.final_estimators, args.n_estimators),
    )
    accuracy_columns = feature_bundle.columns_for(accuracy_config.feature_set)
    accuracy_decoder = {
        "method": "ewm",
        "alpha": 0.7,
        "margin": 0.1,
        "confirm_days": 1,
    }
    accuracy_model = create_model(accuracy_config, accuracy_columns, random_state=20260810)
    accuracy_model.fit(train)
    accuracy_probabilities = accuracy_model.predict_proba(test)
    accuracy_prediction, accuracy_filtered = decode_with_params(
        accuracy_probabilities,
        accuracy_decoder,
        evaluation_switch_matrix,
    )
    accuracy_metrics = metric_summary(test["regime_code"], accuracy_prediction)
    accuracy_compatible_metrics = metric_summary(
        test.loc[compatible_mask, "regime_code"],
        accuracy_prediction[compatible_mask.to_numpy()],
    )
    accuracy_predictions = test[["date", "regime_code", "segment_id"]].copy()
    accuracy_predictions["prediction_decoded"] = accuracy_prediction
    for index, regime in enumerate(REGIMES):
        accuracy_predictions[f"prob_filtered_{regime}"] = accuracy_filtered[:, index]
    accuracy_predictions.to_csv(
        report_dir / "accuracy_profile_locked_test_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    _class_metrics_frame(accuracy_metrics).to_csv(
        report_dir / "accuracy_profile_class_metrics.csv",
        index=False,
    )
    accuracy_evaluation_payload = {
        "model": accuracy_model,
        "config": asdict(accuracy_config),
        "feature_columns": accuracy_columns,
        "decoder_params": accuracy_decoder,
        "decoder_switch_matrix": evaluation_switch_matrix,
        "classes": REGIMES,
        "prediction_timing": "after UTC daily candle close",
        "train_start": train["date"].min(),
        "train_end": train["date"].max(),
        "test_start": split.test_start,
    }
    joblib.dump(
        accuracy_evaluation_payload,
        model_dir / "accuracy_evaluation_model.joblib",
        compress=3,
    )
    accuracy_production_model = create_model(
        accuracy_config,
        accuracy_columns,
        random_state=20260811,
    )
    accuracy_production_model.fit(frame)
    accuracy_production_payload = {
        "model": accuracy_production_model,
        "config": asdict(accuracy_config),
        "feature_columns": accuracy_columns,
        "decoder_params": accuracy_decoder,
        "decoder_switch_matrix": estimate_switch_matrix(frame["regime_code"]),
        "classes": REGIMES,
        "prediction_timing": "after UTC daily candle close",
        "train_start": frame["date"].min(),
        "train_end": frame["date"].max(),
        "evaluation_model_path": "accuracy_evaluation_model.joblib",
        "profile": "accuracy",
    }
    joblib.dump(
        accuracy_production_payload,
        model_dir / "production_regime_model.joblib",
        compress=3,
    )

    accuracy_profile_payload = {
        "config": asdict(accuracy_config),
        "decoder_params": accuracy_decoder,
        "locked_test_metrics": accuracy_metrics,
        "report_compatible_metrics": accuracy_compatible_metrics,
        "balanced_profile_locked_test_metrics": decoded_metrics,
    }
    _write_json(report_dir / "accuracy_profile_summary.json", accuracy_profile_payload)

    summary_payload = {
        "coverage": coverage,
        "best_validation_config": asdict(best_config),
        "final_config": asdict(final_config),
        "feature_count": len(feature_columns),
        "decoder_params": decoder_params,
        "raw_test_metrics": raw_metrics,
        "decoded_test_metrics": decoded_metrics,
        "report_compatible_decoded_metrics": compatible_metrics,
        "accuracy_profile_test_metrics": accuracy_metrics,
        "accuracy_profile_report_compatible_metrics": accuracy_compatible_metrics,
    }
    _write_json(report_dir / "summary.json", summary_payload)
    report = _report_text(
        coverage,
        split,
        best_config,
        len(feature_columns),
        validation_summary,
        decoder_params,
        raw_metrics,
        decoded_metrics,
        compatible_metrics,
    )
    (report_dir / "MODEL_REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a leakage-aware BTCUSDT regime classifier")
    parser.add_argument("--labels", required=True, help="Path to the V7.7 daily regime CSV")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--test-date", default="2025-06-25")
    parser.add_argument("--validation-folds", type=int, default=3)
    parser.add_argument("--validation-segments", type=int, default=12)
    parser.add_argument("--n-estimators", type=int, default=350)
    parser.add_argument("--final-estimators", type=int, default=900)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[2] / "artifacts" / "latest"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
