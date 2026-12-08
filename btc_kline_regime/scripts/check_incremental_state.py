"""Diagnose whether a persisted daily state can safely process its current data file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from btc_kline_regime.calculation.config import load_config
from btc_kline_regime.calculation.engine import (
    IncrementalUpdateError,
    KlineRegimeEngine,
    _bars_digest,
)
from btc_kline_regime.calculation.io import load_daily_bars
from btc_kline_regime.calculation.models import IncrementalState
from btc_kline_regime.calculation.validation import prepare_daily_bars


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--state-file", required=True)
    args = parser.parse_args()

    engine = KlineRegimeEngine(load_config(args.config))
    bars = load_daily_bars(args.input, input_frequency="1d")
    payload = json.loads(Path(args.state_file).read_text(encoding="utf-8"))
    state = IncrementalState.from_dict(payload)
    prepared = prepare_daily_bars(bars, engine.config)
    diagnostics = {
        "state_calculation_version": state.calculation_version,
        "state_config_digest": state.config_digest,
        "active_config_digest": engine.config_digest,
        "state_bars_digest": state.bars_digest,
        "current_bars_digest": _bars_digest(prepared),
        "legacy_raw_float_digest": _legacy_raw_float_digest(prepared),
        "latest_bar": prepared["timestamp"].iloc[-1].isoformat(),
    }
    try:
        update = engine.classify_incremental(prepared, state)
    except IncrementalUpdateError as exc:
        payload = {"status": "blocked", "reason": str(exc), **diagnostics}
        print(json.dumps(payload, ensure_ascii=False))
        return 1
    print(
        json.dumps(
            {
                "status": "ok",
                "processed_new_bar": update.processed_new_bar,
                "as_of_time": update.result.as_of_time.isoformat(),
                **diagnostics,
            },
            ensure_ascii=False,
        )
    )
    return 0


def _legacy_raw_float_digest(bars):
    columns = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "repaired",
        "anomaly_flags",
        "source_status",
        "quality_level",
    ]
    fingerprint = bars.loc[:, columns].copy()
    fingerprint["timestamp"] = pd.to_datetime(fingerprint["timestamp"], utc=True).astype("int64")
    for column in ("open", "high", "low", "close"):
        fingerprint[column] = pd.to_numeric(fingerprint[column], errors="raise")
    fingerprint["repaired"] = fingerprint["repaired"].astype(bool)
    fingerprint["anomaly_flags"] = fingerprint["anomaly_flags"].astype(str)
    fingerprint["source_status"] = fingerprint["source_status"].astype(str)
    fingerprint["quality_level"] = fingerprint["quality_level"].astype(str)
    row_hashes = pd.util.hash_pandas_object(fingerprint, index=False).to_numpy(dtype="uint64")
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
