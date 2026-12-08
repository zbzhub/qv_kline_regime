from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import datetime

import numpy as np
import pandas as pd

from .classifier import classify_raw
from .config import RegimeConfig, config_digest, load_config
from .indicators import compute_feature_frame, snapshot_from_row
from .models import IncrementalRun, IncrementalState, RegimeResult, StateMemory
from .state_machine import apply_state_machine, calculate_transition_risk
from .validation import DataValidationError, evaluate_data_quality, prepare_daily_bars


class IncrementalUpdateError(DataValidationError):
    """Raised when a one-bar update cannot safely continue from persisted state."""


class KlineRegimeEngine:
    def __init__(self, config: RegimeConfig | None = None):
        self.config = config or load_config()
        self.config.validate()
        self.config_digest = config_digest(self.config)

    def classify_latest(
        self,
        bars: pd.DataFrame,
        *,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> RegimeResult:
        results = self.classify_history(bars, symbol=symbol, market=market, source=source)
        if not results:
            raise DataValidationError("no date has enough valid features to classify")
        return results[-1]

    def classify_point_in_time(
        self,
        bars: pd.DataFrame,
        as_of_time: str | datetime | pd.Timestamp,
        *,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> RegimeResult:
        cutoff = _as_utc_timestamp(as_of_time)
        canonical_time = pd.to_datetime(bars[_timestamp_column(bars)], utc=True, errors="coerce")
        truncated = bars.loc[canonical_time <= cutoff].copy()
        return self.classify_latest(truncated, symbol=symbol, market=market, source=source)

    def classify_history(
        self,
        bars: pd.DataFrame,
        *,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> list[RegimeResult]:
        results, _ = self.bootstrap_incremental(
            bars,
            symbol=symbol,
            market=market,
            source=source,
        )
        return results

    def classify_range(
        self,
        bars: pd.DataFrame,
        *,
        start: str | datetime | pd.Timestamp | None = None,
        end: str | datetime | pd.Timestamp | None = None,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> list[RegimeResult]:
        """Replay causally, then return only results inside the requested UTC date range."""
        results = self.classify_history(bars, symbol=symbol, market=market, source=source)
        lower = _as_utc_timestamp(start or self.config.data.default_start_date)
        upper = _as_utc_timestamp(end) if end is not None else None
        if upper is not None and upper < lower:
            raise ValueError("end must not be earlier than start")
        return [
            result
            for result in results
            if result.as_of_time >= lower.to_pydatetime()
            and (upper is None or result.as_of_time <= upper.to_pydatetime())
        ]

    def bootstrap_incremental(
        self,
        bars: pd.DataFrame,
        *,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> tuple[list[RegimeResult], IncrementalState]:
        """Build full history once and return state for exact one-bar daily updates."""
        prepared = prepare_daily_bars(bars, self.config)
        results, memory = self._classify_prepared_history(
            prepared,
            symbol=symbol,
            market=market,
            source=source,
        )
        if not results:
            raise DataValidationError("no date has enough valid features to classify")
        latest = results[-1]
        return results, IncrementalState(
            as_of_time=latest.as_of_time,
            memory=memory,
            calculation_version=self.config.model.version,
            config_digest=self.config_digest,
            bars_digest=_bars_digest(prepared),
            latest_result=latest,
        )

    def classify_incremental(
        self,
        bars: pd.DataFrame,
        state: IncrementalState,
        *,
        symbol: str | None = None,
        market: str | None = None,
        source: str | None = None,
    ) -> IncrementalRun:
        """Classify exactly one newly closed daily bar from persisted state memory.

        The feature frame is rebuilt causally from the input history so ATR, ADX and
        historical percentiles remain identical to a full replay. Only the latest row
        enters the raw classifier and state machine. If historical data changed or more
        than one daily bar is missing, callers must run ``bootstrap_incremental`` again.
        """
        if state.calculation_version != self.config.model.version:
            raise IncrementalUpdateError(
                "incremental state calculation_version does not match the active config"
            )
        if state.config_digest != self.config_digest:
            raise IncrementalUpdateError(
                "incremental state config_digest does not match the active config; "
                "a manual recompute is required"
            )
        try:
            prepared = prepare_daily_bars(bars, self.config)
        except DataValidationError as exc:
            raise IncrementalUpdateError(f"incremental input failed validation: {exc}") from exc
        latest_time = _as_utc_timestamp(prepared["timestamp"].iloc[-1])
        prior_time = _as_utc_timestamp(state.as_of_time)
        prior_bars = prepared.loc[pd.to_datetime(prepared["timestamp"], utc=True) <= prior_time]
        if prior_bars.empty or _as_utc_timestamp(prior_bars["timestamp"].iloc[-1]) != prior_time:
            raise IncrementalUpdateError("incremental state is not present in the supplied bars")
        if _bars_digest(prior_bars) != state.bars_digest:
            raise IncrementalUpdateError("historical bars changed; a full replay is required")
        if latest_time < prior_time:
            raise IncrementalUpdateError("supplied bars end before the incremental state")
        if latest_time == prior_time:
            return IncrementalRun(
                result=state.latest_result,
                state=state,
                processed_new_bar=False,
            )
        if latest_time != prior_time + pd.Timedelta(days=1):
            raise IncrementalUpdateError("incremental update requires exactly one new daily bar")

        feature_frame = compute_feature_frame(prepared, self.config)
        features = snapshot_from_row(feature_frame.iloc[-1])
        if not features.all_finite():
            raise DataValidationError("latest daily bar does not have enough valid features")
        quality = evaluate_data_quality(prepared, self.config)
        decision = classify_raw(features, quality, self.config)
        transition = apply_state_machine(decision, features, quality, state.memory, self.config)
        result = self._build_result(
            features=features,
            quality=quality,
            decision=decision,
            transition=transition,
            symbol=symbol,
            market=market,
            source=source,
        )
        next_state = IncrementalState(
            as_of_time=result.as_of_time,
            memory=transition.memory,
            calculation_version=self.config.model.version,
            config_digest=self.config_digest,
            bars_digest=_bars_digest(prepared),
            latest_result=result,
        )
        return IncrementalRun(result=result, state=next_state, processed_new_bar=True)

    def _classify_prepared_history(
        self,
        prepared: pd.DataFrame,
        *,
        symbol: str | None,
        market: str | None,
        source: str | None,
    ) -> tuple[list[RegimeResult], StateMemory]:
        feature_frame = compute_feature_frame(prepared, self.config)
        memory = StateMemory()
        results: list[RegimeResult] = []
        start_index = self.config.data.min_bars - 1

        for index in range(start_index, len(prepared)):
            features = snapshot_from_row(feature_frame.iloc[index])
            if not features.all_finite():
                continue
            quality = evaluate_data_quality(prepared.iloc[: index + 1], self.config)
            # The initial stable state is only created from a usable observation.
            # Otherwise a damaged first bar could anchor the whole later state sequence.
            if memory.stable_state is None and not quality.usable_for_transition:
                continue
            decision = classify_raw(features, quality, self.config)
            transition = apply_state_machine(decision, features, quality, memory, self.config)
            results.append(
                self._build_result(
                    features=features,
                    quality=quality,
                    decision=decision,
                    transition=transition,
                    symbol=symbol,
                    market=market,
                    source=source,
                )
            )
            memory = transition.memory
        return results, memory

    def _build_result(
        self,
        *,
        features,
        quality,
        decision,
        transition,
        symbol: str | None,
        market: str | None,
        source: str | None,
    ) -> RegimeResult:
        confidence = decision.base_confidence
        if transition.pending_state is not None:
            confidence *= 0.80
        confidence = float(np.clip(min(confidence, quality.confidence_cap), 0.0, 1.0))
        transition_risk = calculate_transition_risk(features, decision, transition, self.config)
        return RegimeResult(
            symbol=symbol or self.config.data.symbol,
            market=market or self.config.data.market,
            interval=self.config.data.interval,
            as_of_time=features.as_of_time,
            data_source=source or self.config.data.source,
            window=self.config.windows.shape,
            raw_state=decision.raw_state,
            stable_state=transition.stable_state,
            previous_stable_state=transition.previous_stable_state,
            pending_state=transition.pending_state,
            pending_days=transition.pending_days,
            state_changed=transition.state_changed,
            change_reason=transition.change_reason,
            confidence=confidence,
            raw_confidence=decision.base_confidence,
            transition_risk=transition_risk,
            transition_rule=transition.transition_rule,
            features=features,
            reason_codes=decision.reason_codes,
            quality=quality,
            calculation_version=self.config.model.version,
            config_digest=self.config_digest,
        )

    @staticmethod
    def results_frame(results: Iterable[RegimeResult]) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for result in results:
            payload = result.to_dict()
            features = payload.pop("features")
            quality = payload.pop("quality")
            payload.update({f"feature_{key}": value for key, value in features.items()})
            payload.update({f"quality_{key}": value for key, value in quality.items()})
            payload["reason_codes"] = "|".join(payload["reason_codes"])
            rows.append(payload)
        return pd.DataFrame(rows)


def _timestamp_column(frame: pd.DataFrame) -> str:
    lower = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in ("timestamp", "datetime", "date", "open_time", "start_time"):
        if candidate in lower:
            return lower[candidate]
    raise DataValidationError("cannot identify timestamp column")


def _as_utc_timestamp(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _bars_digest(bars: pd.DataFrame) -> str:
    """Fingerprint input fields with Binance-compatible decimal precision.

    The state is persisted next to a CSV cache. Hashing raw binary floats would
    falsely report a historical revision after an otherwise lossless CSV round
    trip, so OHLC values are canonicalized to the source's eight decimal places.
    """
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
    timestamps = pd.to_datetime(fingerprint["timestamp"], utc=True)
    fingerprint["timestamp"] = timestamps.astype("datetime64[ns, UTC]").astype("int64")
    for column in ("open", "high", "low", "close"):
        values = pd.to_numeric(fingerprint[column], errors="raise")
        fingerprint[column] = values.map(lambda value: f"{float(value):.8f}")
    fingerprint["repaired"] = fingerprint["repaired"].astype(bool)
    for column in ("anomaly_flags", "source_status", "quality_level"):
        fingerprint[column] = fingerprint[column].map(_canonical_quality_value)
    row_hashes = pd.util.hash_pandas_object(fingerprint, index=False).to_numpy(dtype="uint64")
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def _canonical_quality_value(value: object) -> str:
    """Normalize CSV type changes while preserving meaningful quality status changes."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.8f}"
    text = str(value).strip()
    try:
        return f"{float(text):.8f}"
    except ValueError:
        return text.lower()
