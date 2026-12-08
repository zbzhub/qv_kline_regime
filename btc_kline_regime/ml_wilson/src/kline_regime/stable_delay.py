from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .constants import REGIMES
from .features import build_features
from .modeling import (
    ModelConfig,
    create_model,
    decode_with_params,
    estimate_switch_matrix,
    labels_from_probabilities,
    metric_summary,
    tune_decoder,
)


DEFAULT_VALIDATION_START = "2025-04-08"
DEFAULT_TEST_START = "2025-11-22"
DEFAULT_FEATURE_SET = "core_lag_smooth"


def wilson_default_config(n_estimators: int = 900) -> ModelConfig:
    """Return the accuracy-oriented Wilson production recipe."""

    return ModelConfig(
        name="wilson_et_hier_core_lag_smooth_leaf3",
        feature_set=DEFAULT_FEATURE_SET,
        architecture="hierarchical",
        estimator="extra_trees",
        min_samples_leaf=3,
        max_features="sqrt",
        n_estimators=n_estimators,
        weight_mode="segment",
        boundary_days=2,
        boundary_weight=0.65,
    )


def load_stable_snapshot(path: str | Path) -> pd.DataFrame:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("days", payload)
    if not isinstance(rows, list):
        raise ValueError("stable snapshot must contain a days list")
    frame = pd.DataFrame(rows)
    required = {"date", "open", "high", "low", "close", "volume", "state"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"stable snapshot is missing columns: {sorted(missing)}")
    frame = frame.rename(columns={"state": "regime_code"})
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.tz_localize(None)
    frame = frame.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    numeric = ["open", "high", "low", "close", "volume"]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    invalid = sorted(set(frame["regime_code"].dropna()) - set(REGIMES))
    if invalid:
        raise ValueError(f"stable snapshot contains unsupported regimes: {invalid}")
    if frame["regime_code"].isna().any():
        raise ValueError("stable snapshot contains unlabeled rows")
    if frame["date"].diff().dropna().ne(pd.Timedelta(days=1)).any():
        raise ValueError("stable snapshot must be calendar-day continuous")
    if (frame[numeric] < 0).any().any() or frame[numeric].isna().any().any():
        raise ValueError("stable snapshot contains invalid OHLCV values")
    if (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("stable snapshot contains invalid daily highs")
    if (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("stable snapshot contains invalid daily lows")

    changes = frame["regime_code"].ne(frame["regime_code"].shift())
    frame["segment_id"] = changes.cumsum().astype(int)

    # The selected 177-feature Wilson profile does not consume activity fields,
    # but build_features validates and constructs every feature group.
    frame["quote_volume"] = frame["volume"] * frame["close"]
    frame["trades"] = 0.0
    frame["taker_buy_base_volume"] = frame["volume"] * 0.5
    frame["taker_buy_quote_volume"] = frame["quote_volume"] * 0.5
    return frame


def assign_fixed_splits(
    frame: pd.DataFrame,
    *,
    validation_start: str = DEFAULT_VALIDATION_START,
    test_start: str = DEFAULT_TEST_START,
) -> pd.DataFrame:
    validation_date = pd.Timestamp(validation_start)
    test_date = pd.Timestamp(test_start)
    if validation_date >= test_date:
        raise ValueError("validation_start must precede test_start")
    result = frame.copy()
    result["split"] = "train"
    result.loc[result["date"] >= validation_date, "split"] = "validation"
    result.loc[result["date"] >= test_date, "split"] = "test"
    for segment_id, group in result.groupby("segment_id", sort=False):
        if group["split"].nunique() != 1:
            raise ValueError(f"split boundary cuts Stable segment {segment_id}")
    if set(result["split"]) != {"train", "validation", "test"}:
        raise ValueError("fixed split must contain train, validation, and test rows")
    return result


def build_delayed_dataset(
    frame: pd.DataFrame,
    *,
    observation_days: int,
    feature_set: str = DEFAULT_FEATURE_SET,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Map target D to features observed through D+n-1 without crossing splits."""

    if observation_days < 1:
        raise ValueError("observation_days must be at least 1")
    bundle = build_features(frame)
    feature_columns = bundle.columns_for(feature_set)
    valid_features = bundle.frame[feature_columns].notna().all(axis=1).to_numpy()
    delay = observation_days - 1
    target_positions = np.arange(max(0, len(frame) - delay), dtype=int)
    observation_positions = target_positions + delay
    split_values = frame["split"].to_numpy()
    active = np.isin(split_values[target_positions], ["train", "validation", "test"])
    same_split = split_values[target_positions] == split_values[observation_positions]
    otherwise_valid = active & valid_features[observation_positions]
    keep = otherwise_valid & same_split
    kept_targets = target_positions[keep]
    kept_observations = observation_positions[keep]

    target = frame.iloc[kept_targets].reset_index(drop=True)
    observed_features = bundle.frame.iloc[kept_observations][feature_columns].reset_index(drop=True)
    samples = pd.DataFrame(
        {
            "date": target["date"],
            "observation_date": frame.iloc[kept_observations]["date"].reset_index(drop=True),
            "regime_code": target["regime_code"],
            "segment_id": target["segment_id"].astype(int),
            "split": target["split"],
        }
    )
    samples = pd.concat([samples, observed_features], axis=1)
    metadata = {
        "observation_days": observation_days,
        "classification_delay_days": delay,
        "unclassified_tail_rows": delay,
        "purged_cross_split_rows": int(np.count_nonzero(otherwise_valid & ~same_split)),
        "warmup_rows": int(np.count_nonzero(~valid_features)),
    }
    return samples, feature_columns, metadata


def boundary_tolerant_accuracy(
    truth: list[str] | np.ndarray,
    prediction: list[str] | np.ndarray,
    *,
    days: int = 3,
) -> float:
    truth_values = np.asarray(truth, dtype=object)
    predictions = np.asarray(prediction, dtype=object)
    correct = 0
    for index, value in enumerate(predictions):
        left = max(0, index - days)
        right = min(len(truth_values), index + days + 1)
        correct += int(value in truth_values[left:right])
    return correct / max(1, len(truth_values))


def run_stable_delay_experiment(
    *,
    snapshot: str | Path,
    output_dir: str | Path,
    observation_days: int,
    validation_start: str = DEFAULT_VALIDATION_START,
    test_start: str = DEFAULT_TEST_START,
    n_estimators: int = 900,
    random_state: int = 20260811,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    frame = assign_fixed_splits(
        load_stable_snapshot(snapshot),
        validation_start=validation_start,
        test_start=test_start,
    )
    samples, feature_columns, delay_metadata = build_delayed_dataset(
        frame,
        observation_days=observation_days,
    )
    train = samples.loc[samples["split"].eq("train")].reset_index(drop=True)
    validation = samples.loc[samples["split"].eq("validation")].reset_index(drop=True)
    test = samples.loc[samples["split"].eq("test")].reset_index(drop=True)
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("delayed dataset produced an empty split")

    config = wilson_default_config(n_estimators=n_estimators)
    model = create_model(config, feature_columns, random_state=random_state)
    model.fit(train)
    validation_probabilities = model.predict_proba(validation)
    decoder_params, decoder_leaderboard = tune_decoder(
        [
            (
                validation["regime_code"].to_numpy(dtype=object),
                validation_probabilities,
                train["regime_code"].to_numpy(dtype=object),
            )
        ]
    )
    switch_matrix = estimate_switch_matrix(train["regime_code"])
    validation_prediction, _ = decode_with_params(
        validation_probabilities,
        decoder_params,
        switch_matrix,
    )

    test_probabilities = model.predict_proba(test)
    raw_prediction = labels_from_probabilities(test_probabilities)
    decoded_prediction, filtered_probabilities = decode_with_params(
        test_probabilities,
        decoder_params,
        switch_matrix,
    )
    raw_metrics = metric_summary(test["regime_code"], raw_prediction)
    decoded_metrics = metric_summary(test["regime_code"], decoded_prediction)
    tolerant_accuracy = boundary_tolerant_accuracy(
        test["regime_code"].to_numpy(dtype=object),
        decoded_prediction,
    )

    predictions = test[
        ["date", "observation_date", "regime_code", "segment_id"]
    ].rename(columns={"regime_code": "actual_state"})
    predictions["raw_predicted_state"] = raw_prediction
    predictions["predicted_state"] = decoded_prediction
    predictions["confidence"] = filtered_probabilities.max(axis=1)
    for index, regime in enumerate(REGIMES):
        predictions[f"prob_{regime.lower()}"] = filtered_probabilities[:, index]
    predictions.to_csv(
        output_path / "locked_test_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    decoder_leaderboard.to_csv(output_path / "decoder_leaderboard.csv", index=False)

    experiment: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": str(Path(snapshot).resolve()),
        "data_first_date": frame["date"].min().date().isoformat(),
        "data_last_date": frame["date"].max().date().isoformat(),
        "data_rows": len(frame),
        "segments": int(frame["segment_id"].nunique()),
        "feature_set": DEFAULT_FEATURE_SET,
        "feature_count": len(feature_columns),
        "model_config": asdict(config),
        "decoder_params": decoder_params,
        **delay_metadata,
        "splits": {
            name: {
                "start": group["date"].min().date().isoformat(),
                "end": group["date"].max().date().isoformat(),
                "observation_end": group["observation_date"].max().date().isoformat(),
                "rows": len(group),
                "segments": int(group["segment_id"].nunique()),
            }
            for name, group in (("train", train), ("validation", validation), ("test", test))
        },
        "validation_metrics": metric_summary(
            validation["regime_code"], validation_prediction
        ),
        "test_raw_metrics": raw_metrics,
        "test_decoded_metrics": decoded_metrics,
        "boundary_tolerant_accuracy": tolerant_accuracy,
        "test_class_counts": {
            regime: int(test["regime_code"].eq(regime).sum()) for regime in REGIMES
        },
    }
    (output_path / "experiment.json").write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    joblib.dump(
        {
            "model": model,
            "model_config": asdict(config),
            "feature_columns": feature_columns,
            "decoder_params": decoder_params,
            "decoder_switch_matrix": switch_matrix,
            "observation_days": observation_days,
        },
        output_path / "wilson_stable_model.joblib",
        compress=3,
    )
    return experiment


def _json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serializable: {type(value)!r}")
