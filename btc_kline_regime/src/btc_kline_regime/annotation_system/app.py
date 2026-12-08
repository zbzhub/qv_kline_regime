from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock
from typing import Any

import pandas as pd

from ..storage.config import PostgresSettings
from ..storage.postgres import RegimeSnapshot, connect_postgres, fetch_regime_snapshots
from ..storage.stable import (
    apply_stable_schema_migration,
    fetch_stable_annotation_days,
    stable_payload,
    update_stable_labels,
)
from .store import ANNOTATION_START_DATE, AnnotationRevisionConflict, AnnotationStore

LOGGER = logging.getLogger(__name__)
SnapshotLoader = Callable[[PostgresSettings, str], list[RegimeSnapshot]]
StableLoader = Callable[[PostgresSettings], dict[str, Any]]
StableWriter = Callable[[PostgresSettings, Mapping[str, Any]], dict[str, Any]]


class RegimeAnnotationRuntime:
    """Read-only regime and K-line reader for the browser annotation service."""

    def __init__(
        self,
        *,
        runtime_dir: str | Path,
        database: PostgresSettings,
        visible_days: int = 90,
        refresh_seconds: int = 300,
        snapshot_loader: SnapshotLoader | None = None,
        stable_loader: StableLoader | None = None,
        stable_writer: StableWriter | None = None,
    ):
        if visible_days < 30:
            raise ValueError("visible_days must be at least 30")
        if refresh_seconds < 30:
            raise ValueError("refresh_seconds must be at least 30")
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.database = database
        self.visible_days = visible_days
        self.refresh_seconds = refresh_seconds
        self.snapshot_loader = snapshot_loader or _load_snapshots_from_postgres
        self.stable_loader = stable_loader or _load_stable_from_postgres
        self.stable_writer = stable_writer or _write_stable_to_postgres
        self.store = AnnotationStore(self.runtime_dir / "annotation.sqlite")
        self._lock = RLock()
        self._bars: pd.DataFrame | None = None
        self._bars_by_version: dict[str, pd.DataFrame] = {}
        self._snapshots_by_version: dict[str, list[RegimeSnapshot]] = {}
        self._default_algorithm_version: str | None = None
        self._latest: RegimeSnapshot | None = None
        self._first_computable_at: str | None = None
        self.last_refresh_at: str | None = None
        self.last_refresh_error: str | None = None

    def bootstrap(self) -> dict[str, Any]:
        self.refresh()
        return self.status()

    def refresh_and_enqueue(self) -> dict[str, Any]:
        self.refresh()
        return self.status()

    def refresh(self) -> list[RegimeSnapshot]:
        """Load versioned database snapshots; this method never calculates regimes."""
        try:
            snapshots = self.snapshot_loader(self.database, ANNOTATION_START_DATE)
            if not snapshots:
                raise RuntimeError("no regime rows are available in PostgreSQL")
            snapshots_by_version = _group_snapshots_by_version(snapshots)
            default_version = (
                "v7"
                if "v7" in snapshots_by_version
                else "v2"
                if "v2" in snapshots_by_version
                else sorted(snapshots_by_version)[0]
            )
            default_snapshots = snapshots_by_version[default_version]
            results = [snapshot.result for snapshot in default_snapshots]
            self.store.add_history_samples(results, visible_days=self.visible_days)
            self.store.add_daily_live_sample(results[-1], visible_days=self.visible_days)
            bars_by_version = {
                version: _snapshot_bars(version_snapshots)
                for version, version_snapshots in snapshots_by_version.items()
            }
            with self._lock:
                self._bars_by_version = bars_by_version
                self._snapshots_by_version = snapshots_by_version
                self._default_algorithm_version = default_version
                self._bars = bars_by_version[default_version]
                self._latest = default_snapshots[-1]
                self._first_computable_at = _timestamp_text(default_snapshots[0].result.as_of_time)
                self.last_refresh_at = _timestamp_text(datetime.now(UTC))
                self.last_refresh_error = None
            return snapshots
        except Exception as exc:
            with self._lock:
                self.last_refresh_error = str(exc)
            raise

    def status(self) -> dict[str, Any]:
        with self._lock:
            latest = self._latest.result.to_dict() if self._latest else None
            next_refresh_at = datetime.now(UTC) + timedelta(seconds=self.refresh_seconds)
            return {
                "status": "ok"
                if self._latest is not None and self.last_refresh_error is None
                else "degraded",
                "data_mode": "postgres_read_only",
                "stable_data_mode": "postgres_read_write",
                "last_refresh_at": self.last_refresh_at,
                "last_refresh_error": self.last_refresh_error,
                "next_refresh_at": _timestamp_text(next_refresh_at),
                "latest": latest,
                "default_algorithm_version": self._default_algorithm_version,
                "available_versions": self._version_catalog_locked(),
                "history": {
                    "first_computable_at": self._first_computable_at,
                    "last_computable_at": latest["as_of_time"] if latest else None,
                },
                "annotation": self.store.stats(),
            }

    def task_payload(
        self, task: Mapping[str, Any], algorithm_version: str | None = None
    ) -> dict[str, Any]:
        with self._lock:
            version = self._resolve_version_locked(algorithm_version)
            bars = self._bars_by_version.get(version)
            if bars is None:
                raise RuntimeError("PostgreSQL K-line data has not been initialized")
            index_by_timestamp = {
                _timestamp_text(timestamp): index
                for index, timestamp in enumerate(bars["timestamp"].tolist())
            }
            index = index_by_timestamp.get(str(task["as_of_time"]))
            if index is None:
                raise ValueError("the annotation sample is absent from PostgreSQL K-line data")
            visible_days = int(task["visible_days"])
            context = bars.iloc[max(0, index - visible_days + 1) : index + 1]
        candles = [
            {
                "timestamp": _timestamp_text(row.timestamp),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": _optional_float(row.volume),
            }
            for row in context.itertuples(index=False)
        ]
        sample = {
            "sample_id": task["sample_id"],
            "symbol": task["symbol"],
            "interval": task["interval"],
            "as_of_time": task["as_of_time"],
            "visible_days": visible_days,
            "shown_days": len(candles),
            "annotation_start_date": ANNOTATION_START_DATE,
            "algorithm_version": version,
            "task_kind": task["task_kind"],
        }
        if "progress" in task:
            sample["progress"] = task["progress"]
        if "already_labeled" in task:
            sample["already_labeled"] = task["already_labeled"]
        payload = {"sample": sample, "candles": candles}
        if "blind_labels" in task:
            payload["blind_labels"] = task["blind_labels"]
        return payload

    def history_payload(
        self, annotator: str, algorithm_version: str | None = None
    ) -> dict[str, Any]:
        """Build the chart from PostgreSQL K-lines and the SQLite annotation overlay."""
        summary = {str(item["as_of_time"]): item for item in self.store.history_overview(annotator)}
        with self._lock:
            version = self._resolve_version_locked(algorithm_version)
            snapshots = list(self._snapshots_by_version.get(version, []))
            versions = self._version_catalog_locked()
            if not snapshots:
                raise RuntimeError("PostgreSQL K-line data has not been initialized")
        days: list[dict[str, Any]] = []
        for snapshot in snapshots:
            result = snapshot.result.to_dict()
            timestamp = _timestamp_text(snapshot.result.as_of_time)
            item = summary.get(timestamp)
            if item is None:
                continue
            candle = snapshot.candle_payload()
            days.append(
                {
                    **item,
                    "timestamp": timestamp,
                    "open": float(candle["open"]),
                    "high": float(candle["high"]),
                    "low": float(candle["low"]),
                    "close": float(candle["close"]),
                    "volume": _optional_float(candle["volume"]),
                    "algorithm_version": version,
                    "calculation_version": result["calculation_version"],
                    "model_raw_state": result["raw_state"],
                    "model_stable_state": result["stable_state"],
                    "model_pending_state": result["pending_state"],
                    "model_change_reason": result["change_reason"],
                    "model_state_changed": bool(result["state_changed"]),
                }
            )
        return {
            "annotation_start_date": ANNOTATION_START_DATE,
            "default_algorithm_version": self._default_algorithm_version,
            "selected_algorithm_version": version,
            "available_versions": versions,
            "days": days,
        }

    def compare_payload(self, algorithm_versions: list[str] | None = None) -> dict[str, Any]:
        """Align selected algorithm generations on one UTC K-line timeline."""
        with self._lock:
            available_versions = list(self._snapshots_by_version)
            if not available_versions:
                raise RuntimeError("PostgreSQL K-line data has not been initialized")
            requested = algorithm_versions or available_versions
            selected_versions = list(dict.fromkeys(str(item).lower() for item in requested))
            if not selected_versions:
                raise ValueError("select at least one algorithm version")
            unknown = [item for item in selected_versions if item not in self._snapshots_by_version]
            if unknown:
                raise ValueError(f"algorithm version is unavailable: {', '.join(unknown)}")
            if len(selected_versions) > 8:
                raise ValueError("at most eight algorithm versions can be compared")
            snapshots_by_version = {
                version: list(self._snapshots_by_version[version]) for version in selected_versions
            }
            version_catalog = self._version_catalog_locked()

        aligned: dict[str, dict[str, RegimeSnapshot]] = {}
        for version, snapshots in snapshots_by_version.items():
            for snapshot in snapshots:
                timestamp = _timestamp_text(snapshot.result.as_of_time)
                aligned.setdefault(timestamp, {})[version] = snapshot

        days: list[dict[str, Any]] = []
        for timestamp in sorted(aligned):
            version_snapshots = aligned[timestamp]
            candle_snapshot = next(
                version_snapshots[version]
                for version in selected_versions
                if version in version_snapshots
            )
            candle = candle_snapshot.candle_payload()
            version_results: dict[str, dict[str, Any]] = {}
            for version in selected_versions:
                snapshot = version_snapshots.get(version)
                if snapshot is None:
                    continue
                result = snapshot.result
                version_results[version] = {
                    "raw_state": result.raw_state.value,
                    "stable_state": result.stable_state.value,
                    "calculation_version": result.calculation_version,
                    "confidence": result.confidence,
                    "state_changed": result.state_changed,
                    "change_reason": result.change_reason,
                }
            days.append(
                {
                    "timestamp": timestamp,
                    "open": float(candle["open"]),
                    "high": float(candle["high"]),
                    "low": float(candle["low"]),
                    "close": float(candle["close"]),
                    "volume": _optional_float(candle["volume"]),
                    "versions": version_results,
                }
            )
        return {
            "available_versions": version_catalog,
            "selected_versions": selected_versions,
            "days": days,
        }

    def segment_annotation_payload(
        self, annotator: str, algorithm_version: str | None = None
    ) -> dict[str, Any]:
        """Return the selected source track, one editable draft, and read-only peers."""
        with self._lock:
            version = self._resolve_segment_version_locked(algorithm_version)
            snapshots = list(self._snapshots_by_version.get(version, []))
            if not snapshots:
                raise ValueError(f"{version.upper()} algorithm data is unavailable")
            versions = [
                item for item in self._version_catalog_locked() if item["id"] in {"v3", "v7"}
            ]
        system_segments = _segments_from_snapshots(snapshots)
        calculation_version = snapshots[-1].result.calculation_version
        mine = self.store.segment_annotation_set(annotator)
        if mine is None:
            mine = {
                "annotator": annotator,
                "base_algorithm_version": version,
                "base_calculation_version": calculation_version,
                "revision": 0,
                "created_at": None,
                "updated_at": None,
                "persisted": False,
                "segments": [{**segment, "source": "SYSTEM_COPY"} for segment in system_segments],
            }
        else:
            mine["persisted"] = True
        peers = self.store.other_segment_annotation_sets(annotator)
        for peer in peers:
            peer["persisted"] = True

        days: list[dict[str, Any]] = []
        for snapshot in snapshots:
            candle = snapshot.candle_payload()
            days.append(
                {
                    "timestamp": _timestamp_text(snapshot.result.as_of_time),
                    "open": float(candle["open"]),
                    "high": float(candle["high"]),
                    "low": float(candle["low"]),
                    "close": float(candle["close"]),
                    "volume": _optional_float(candle["volume"]),
                }
            )
        return {
            "annotation_start_date": ANNOTATION_START_DATE,
            "last_date": days[-1]["timestamp"][:10],
            "system": {
                "algorithm_version": version,
                "calculation_version": calculation_version,
                "segments": system_segments,
            },
            "available_versions": versions,
            "mine": mine,
            "peers": peers,
            "days": days,
        }

    def save_segment_annotations(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate a user's date bounds before replacing their complete block draft."""
        with self._lock:
            version = self._resolve_segment_version_locked(
                str(payload.get("algorithm_version", "")) or None
            )
            snapshots = list(self._snapshots_by_version.get(version, []))
            if not snapshots:
                raise ValueError(f"{version.upper()} algorithm data is unavailable")
        first_date = _timestamp_text(snapshots[0].result.as_of_time)[:10]
        last_date = _timestamp_text(snapshots[-1].result.as_of_time)[:10]
        segments = payload.get("segments", [])
        if not isinstance(segments, list):
            raise ValueError("segments must be a list")
        for segment in segments:
            if not isinstance(segment, Mapping):
                raise ValueError("each segment must be an object")
            start_date = str(segment.get("start_date", ""))
            end_date = str(segment.get("end_date", ""))
            if start_date < first_date or end_date > last_date:
                raise ValueError(f"segment dates must stay between {first_date} and {last_date}")
        return self.store.save_segment_annotation_set(
            annotator=str(payload.get("annotator", "")),
            expected_revision=payload.get("expected_revision", 0),
            base_algorithm_version=version,
            base_calculation_version=snapshots[-1].result.calculation_version,
            segments=segments,
        )

    def copy_segment_annotations(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Replace one user's draft with another saved user's complete block labels."""
        source_annotator = str(payload.get("source_annotator", "")).strip()
        target_annotator = str(payload.get("target_annotator", "")).strip()
        if source_annotator == target_annotator:
            raise ValueError("source and target annotators must be different")
        source = self.store.segment_annotation_set(source_annotator)
        if source is None:
            raise ValueError("source annotator has no saved block annotation")
        return self.store.save_segment_annotation_set(
            annotator=target_annotator,
            expected_revision=payload.get("expected_revision", 0),
            base_algorithm_version=str(source["base_algorithm_version"]),
            base_calculation_version=str(source["base_calculation_version"]),
            segments=source["segments"],
        )

    def delete_segment_annotations(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Delete the current user's saved block annotation."""
        return self.store.delete_segment_annotation_set(
            annotator=str(payload.get("annotator", "")),
            expected_revision=payload.get("expected_revision", 0),
        )

    def stable_regime_payload(self) -> dict[str, Any]:
        return self.stable_loader(self.database)

    def save_stable_regime_label(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.stable_writer(self.database, payload)

    def _resolve_segment_version_locked(self, algorithm_version: str | None) -> str:
        selected = str(algorithm_version or "v7").lower()
        if selected not in {"v3", "v7"}:
            raise ValueError("block annotations support only V3 and V7")
        return self._resolve_version_locked(selected)

    def _resolve_version_locked(self, algorithm_version: str | None) -> str:
        selected = str(algorithm_version or self._default_algorithm_version or "").lower()
        if selected not in self._snapshots_by_version:
            raise ValueError(f"algorithm version is unavailable: {selected or 'unspecified'}")
        return selected

    def _version_catalog_locked(self) -> list[dict[str, Any]]:
        catalog: list[dict[str, Any]] = []
        for version in sorted(self._snapshots_by_version):
            snapshots = self._snapshots_by_version[version]
            calculation_versions = sorted(
                {snapshot.result.calculation_version for snapshot in snapshots}
            )
            catalog.append(
                {
                    "id": version,
                    "label": version.upper(),
                    "latest_calculation_version": snapshots[-1].result.calculation_version,
                    "calculation_versions": calculation_versions,
                    "first_date": _timestamp_text(snapshots[0].result.as_of_time)[:10],
                    "last_date": _timestamp_text(snapshots[-1].result.as_of_time)[:10],
                }
            )
        return catalog


def create_web_app(runtime: RegimeAnnotationRuntime):
    try:
        from fastapi import FastAPI, HTTPException, Query
        from fastapi.responses import HTMLResponse, JSONResponse, Response
    except ImportError as exc:
        raise RuntimeError(
            "web serving requires fastapi and uvicorn; install .[annotation,visual]"
        ) from exc

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            await asyncio.to_thread(runtime.bootstrap)
        except Exception:
            LOGGER.exception("annotation service initial PostgreSQL load failed")
        scheduler = asyncio.create_task(_database_refresh_loop(runtime))
        try:
            yield
        finally:
            scheduler.cancel()
            with suppress(asyncio.CancelledError):
                await scheduler

    assets_dir = Path(__file__).parent / "assets"
    html = (assets_dir / "annotation_ui.html").read_text(encoding="utf-8")
    compare_html = (assets_dir / "compare_ui.html").read_text(encoding="utf-8")
    stable_html = (assets_dir / "stable_ui.html").read_text(encoding="utf-8")
    app = FastAPI(
        title="BTC K-line Regime Annotation", docs_url=None, redoc_url=None, lifespan=lifespan
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return html

    @app.get("/compare", response_class=HTMLResponse)
    def compare() -> str:
        return compare_html

    @app.get("/stable", response_class=HTMLResponse)
    def stable() -> str:
        return stable_html

    @app.get("/api/health")
    def health():
        payload = runtime.status()
        if payload["status"] != "ok":
            return JSONResponse(status_code=503, content=payload)
        return payload

    @app.get("/api/status")
    def status(annotator: str | None = Query(default=None, max_length=80)) -> dict[str, Any]:
        payload = runtime.status()
        payload["annotation"] = runtime.store.stats(annotator)
        return payload

    @app.get("/assets/plotly.min.js", response_class=Response)
    def plotly_js() -> Response:
        try:
            from plotly.offline import get_plotlyjs
        except ImportError as exc:
            raise HTTPException(
                status_code=500, detail="annotation UI requires the visual extra: .[visual]"
            ) from exc
        return Response(content=get_plotlyjs(), media_type="application/javascript")

    @app.get("/api/tasks/next")
    def next_task(annotator: str = Query(min_length=1, max_length=80)) -> dict[str, Any]:
        try:
            task = runtime.store.next_blind_task(annotator)
            return {"task": runtime.task_payload(task) if task else None}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/tasks/by-date")
    def task_by_date(
        annotator: str = Query(min_length=1, max_length=80),
        as_of_date: str = Query(min_length=10, max_length=10),
        algorithm_version: str | None = Query(default=None, max_length=16),
    ) -> dict[str, Any]:
        try:
            task = runtime.store.task_for_date(annotator, as_of_date)
            return {"task": runtime.task_payload(task, algorithm_version)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/history")
    def history(
        annotator: str = Query(min_length=1, max_length=80),
        algorithm_version: str | None = Query(default=None, max_length=16),
    ) -> dict[str, Any]:
        try:
            return runtime.history_payload(annotator, algorithm_version)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/compare")
    def compare_data(
        versions: str | None = Query(default=None, max_length=256),
    ) -> dict[str, Any]:
        try:
            selected = None
            if versions is not None:
                selected = [item.strip() for item in versions.split(",") if item.strip()]
            return runtime.compare_payload(selected)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/stable-regimes")
    def stable_regimes() -> dict[str, Any]:
        try:
            return runtime.stable_regime_payload()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/stable-regimes/label")
    def save_stable_regime_label(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"update": runtime.save_stable_regime_label(payload)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/segment-annotations")
    def segment_annotations(
        annotator: str = Query(min_length=1, max_length=80),
        algorithm_version: str | None = Query(default=None, max_length=16),
    ) -> dict[str, Any]:
        try:
            return runtime.segment_annotation_payload(annotator, algorithm_version)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/segment-annotations")
    def save_segment_annotations(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"annotation_set": runtime.save_segment_annotations(payload)}
        except AnnotationRevisionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/segment-annotations/copy")
    def copy_segment_annotations(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"annotation_set": runtime.copy_segment_annotations(payload)}
        except AnnotationRevisionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/segment-annotations")
    def delete_segment_annotations(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"deleted": runtime.delete_segment_annotations(payload)}
        except AnnotationRevisionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/samples/{sample_id}/annotations")
    def sample_annotations(sample_id: str) -> dict[str, Any]:
        try:
            return runtime.store.sample_annotations(sample_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/annotations")
    def submit_annotation(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"annotation": runtime.store.record_blind_annotation(payload)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/samples/{sample_id}/review")
    def review(
        sample_id: str, annotator: str = Query(min_length=1, max_length=80)
    ) -> dict[str, Any]:
        try:
            return runtime.store.review_after_submission(sample_id, annotator)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/adjudications/next")
    def next_adjudication() -> dict[str, Any]:
        try:
            task = runtime.store.next_adjudication_task()
            return {"task": runtime.task_payload(task) if task else None}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/adjudications")
    def submit_adjudication(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return {"adjudication": runtime.store.record_adjudication(payload)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


async def _database_refresh_loop(runtime: RegimeAnnotationRuntime) -> None:
    while True:
        await asyncio.sleep(runtime.refresh_seconds)
        try:
            await asyncio.to_thread(runtime.refresh_and_enqueue)
            LOGGER.info("annotation service refreshed PostgreSQL regime data")
        except Exception:
            LOGGER.exception("annotation database refresh failed")


def _load_snapshots_from_postgres(
    database: PostgresSettings, start_date: str
) -> list[RegimeSnapshot]:
    connection = connect_postgres(database)
    try:
        return fetch_regime_snapshots(connection, start_date=start_date)
    finally:
        connection.close()


def _load_stable_from_postgres(database: PostgresSettings) -> dict[str, Any]:
    connection = connect_postgres(database)
    try:
        return stable_payload(fetch_stable_annotation_days(connection))
    finally:
        connection.close()


def _write_stable_to_postgres(
    database: PostgresSettings, payload: Mapping[str, Any]
) -> dict[str, Any]:
    connection = connect_postgres(database)
    try:
        apply_stable_schema_migration(connection)
        result = update_stable_labels(connection, payload)
        connection.commit()
        return result
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _group_snapshots_by_version(
    snapshots: list[RegimeSnapshot],
) -> dict[str, list[RegimeSnapshot]]:
    grouped: dict[str, list[RegimeSnapshot]] = {}
    for snapshot in snapshots:
        version = snapshot.algorithm_version.lower()
        grouped.setdefault(version, []).append(snapshot)
    for version, version_snapshots in grouped.items():
        version_snapshots.sort(key=lambda item: item.result.as_of_time)
        dates = [item.result.as_of_time for item in version_snapshots]
        if len(dates) != len(set(dates)):
            raise ValueError(f"duplicate regime date for algorithm version {version}")
    return grouped


def _snapshot_bars(snapshots: list[RegimeSnapshot]) -> pd.DataFrame:
    bars = pd.DataFrame([snapshot.candle_payload() for snapshot in snapshots])
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    return bars


def _segments_from_snapshots(snapshots: list[RegimeSnapshot]) -> list[dict[str, str]]:
    segments: list[dict[str, str]] = []
    for snapshot in snapshots:
        date = _timestamp_text(snapshot.result.as_of_time)[:10]
        state = snapshot.result.stable_state.value
        if segments and segments[-1]["state"] == state:
            segments[-1]["end_date"] = date
        else:
            segments.append(
                {
                    "start_date": date,
                    "end_date": date,
                    "state": state,
                }
            )
    return segments


def _timestamp_text(value: Any) -> str:
    timestamp = pd.Timestamp(value)
    timestamp = (
        timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    )
    return timestamp.isoformat().replace("+00:00", "Z")


def _optional_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if pd.notna(number) else None
