from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .constants import REGIMES
from .data import load_or_download_ohlcv
from .features import build_features
from .modeling import decode_with_params, labels_from_probabilities


def predict(args: argparse.Namespace) -> pd.DataFrame:
    today_utc = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)
    end_date = pd.Timestamp(args.end_date) if args.end_date else today_utc - pd.Timedelta(days=1)
    if end_date >= today_utc:
        raise ValueError("end-date must be a completed UTC candle (yesterday or earlier)")

    payload = joblib.load(Path(args.model))
    feature_columns = list(payload["feature_columns"])
    ohlcv = load_or_download_ohlcv(
        args.ohlcv_cache,
        args.symbol,
        args.interval,
        args.start_date,
        end_date.strftime("%Y-%m-%d"),
        force=args.force_download,
    )
    features = build_features(ohlcv).frame
    usable = features.loc[features[feature_columns].notna().all(axis=1)].copy()
    if usable.empty:
        raise RuntimeError("Not enough completed OHLCV history to build the model features")

    probabilities = payload["model"].predict_proba(usable)
    raw = labels_from_probabilities(probabilities)
    decoder = payload["decoder_params"]
    decoded, smooth = decode_with_params(
        probabilities,
        decoder,
        payload.get("decoder_switch_matrix"),
    )

    result = usable[["date"]].copy()
    result["prediction_raw"] = raw
    result["prediction_decoded"] = decoded
    result["max_probability_raw"] = probabilities.max(axis=1)
    result["max_probability_smooth"] = smooth.max(axis=1)
    for index, regime in enumerate(REGIMES):
        result[f"prob_raw_{regime}"] = probabilities[:, index]
        result[f"prob_smooth_{regime}"] = smooth[:, index]

    result = result.tail(args.output_days).reset_index(drop=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, date_format="%Y-%m-%d")
    latest = result.iloc[-1]
    print(
        f"{latest['date'].date()} {latest['prediction_decoded']} "
        f"(smoothed max probability={latest['max_probability_smooth']:.3f})"
    )
    print(f"Wrote {len(result)} rows to {output.resolve()}")
    return result


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Predict completed BTCUSDT daily regimes")
    parser.add_argument(
        "--model",
        default=str(root / "artifacts/latest/models/production_regime_model.joblib"),
    )
    parser.add_argument(
        "--ohlcv-cache",
        default=str(root / "artifacts/latest/data/BTCUSDT_1d_ohlcv.csv"),
    )
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--start-date", default="2017-08-17")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--output-days", type=int, default=30)
    parser.add_argument(
        "--output",
        default=str(root / "artifacts/latest/predictions/latest_regime_predictions.csv"),
    )
    parser.add_argument("--force-download", action="store_true")
    return parser


def main() -> None:
    predict(build_parser().parse_args())


if __name__ == "__main__":
    main()
