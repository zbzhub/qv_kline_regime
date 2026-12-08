from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..calculation.engine import KlineRegimeEngine
from ..calculation.models import RegimeResult, RegimeState

VALID_STATES = frozenset(state.value for state in RegimeState)
VALID_DIRECTIONS = frozenset({"UP", "FLAT", "DOWN"})
VALID_HUMAN_CONFIDENCE = frozenset({"CLEAR", "UNCERTAIN"})
ANNOTATION_START_DATE = "2016-01-01"
VALID_SEGMENT_SOURCES = frozenset({"SYSTEM_COPY", "HUMAN_EDIT", "HUMAN_NEW"})
VALID_REASON_CODES = frozenset(
    {
        "DIRECTION_CLEAR",
        "PULLBACK_REPEATED",
        "RANGE_NARROW",
        "RANGE_WIDE",
        "BREAKOUT_PENDING",
        "V_REVERSAL",
        "INSUFFICIENT_CONTEXT",
    }
)

STATE_FROM_COMPONENTS = {
    ("UP", "UNILATERAL"): RegimeState.UNILATERAL_UP.value,
    ("UP", "CHOPPY"): RegimeState.CHOPPY_UP.value,
    ("FLAT", "NARROW"): RegimeState.NARROW_RANGE.value,
    ("FLAT", "WIDE"): RegimeState.WIDE_RANGE.value,
    ("DOWN", "UNILATERAL"): RegimeState.UNILATERAL_DOWN.value,
    ("DOWN", "CHOPPY"): RegimeState.CHOPPY_DOWN.value,
}


class AnnotationRevisionConflict(ValueError):
    """Raised when a stale browser attempts to overwrite a newer segment draft."""


def state_from_components(direction: str, style: str) -> str:
    """Map the two-step human choice to a valid production state."""
    key = (str(direction).upper(), str(style).upper())
    try:
        return STATE_FROM_COMPONENTS[key]
    except KeyError as exc:
        raise ValueError("direction and style do not form a valid six-state label") from exc


def build_annotation_samples(
    results: Iterable[RegimeResult],
    *,
    total: int = 480,
    visible_days: int = 90,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Build a reproducible queue with coverage, hard cases, and random controls."""
    if total < 12:
        raise ValueError("total must be at least 12")
    if visible_days < 30:
        raise ValueError("visible_days must be at least 30")

    frame = pd.DataFrame([_sample_row(result, visible_days) for result in results])
    if frame.empty:
        raise ValueError("no regime results are available for annotation")
    frame = frame.loc[frame["as_of_time"].str[:10] >= ANNOTATION_START_DATE]
    if frame.empty:
        raise ValueError(f"no regime results are available from {ANNOTATION_START_DATE}")
    frame = frame.sort_values("as_of_time", kind="stable").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    def append(candidates: pd.DataFrame, count: int, task_kind: str) -> None:
        for _, row in candidates.iterrows():
            if count <= 0 or len(selected) >= total:
                return
            sample_id = str(row["sample_id"])
            if sample_id in selected_ids:
                continue
            payload = row.to_dict()
            payload["task_kind"] = task_kind
            selected.append(payload)
            selected_ids.add(sample_id)
            count -= 1

    balanced_total = total // 2
    per_state, remainder = divmod(balanced_total, len(VALID_STATES))
    for index, state in enumerate(sorted(VALID_STATES)):
        allocation = per_state + (1 if index < remainder else 0)
        candidates = frame.loc[frame["model_stable_state"] == state]
        if not candidates.empty:
            candidates = candidates.iloc[rng.permutation(len(candidates))]
        append(candidates, allocation, "state_balanced")

    boundary_count = min(total - len(selected), total // 4)
    boundary = frame.copy()
    boundary["priority"] = (
        0.50 * (1.0 - boundary["model_confidence"])
        + 0.30 * (boundary["model_transition_risk"] / 100.0)
        + 0.20 * (boundary["model_raw_state"] != boundary["model_stable_state"]).astype(float)
    )
    append(
        boundary.sort_values(["priority", "as_of_time"], ascending=[False, True]),
        boundary_count,
        "boundary",
    )

    transition_count = min(total - len(selected), total // 8)
    transition = frame.loc[
        frame["model_state_changed"].astype(bool)
        | (frame["model_transition_risk"] >= frame["model_transition_risk"].quantile(0.80))
    ]
    if not transition.empty:
        transition = transition.iloc[rng.permutation(len(transition))]
    append(transition, transition_count, "transition")
    append(frame.iloc[rng.permutation(len(frame))], total - len(selected), "random_control")
    return selected


def build_history_samples(
    results: Iterable[RegimeResult], *, visible_days: int = 90
) -> list[dict[str, Any]]:
    """Register every computable date from the public annotation start date onward."""
    if visible_days < 30:
        raise ValueError("visible_days must be at least 30")
    samples = [
        _sample_row(result, visible_days)
        for result in results
        if _result_date(result) >= ANNOTATION_START_DATE
    ]
    for sample in samples:
        sample["task_kind"] = "historical"
    return samples


def initialize_annotation_database(
    *,
    db_path: str | Path,
    bars: pd.DataFrame,
    engine: KlineRegimeEngine,
    symbol: str | None = None,
    market: str | None = None,
    source: str | None = None,
    visible_days: int = 90,
) -> dict[str, Any]:
    results = engine.classify_history(bars, symbol=symbol, market=market, source=source)
    samples = build_history_samples(results, visible_days=visible_days)
    store = AnnotationStore(db_path)
    store.initialize(samples)
    return {
        "database": str(Path(db_path)),
        "samples": len(samples),
        "sample_kinds": _count_by(samples, "task_kind"),
        "states": _count_by(samples, "model_stable_state"),
        "calculation_version": engine.config.model.version,
    }


class AnnotationStore:
    """SQLite persistence for immutable blind labels and consensus decisions."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def initialize(self, samples: Iterable[Mapping[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            self._create_schema(connection)
            existing = int(
                connection.execute("SELECT COUNT(*) FROM annotation_samples").fetchone()[0]
            )
            if existing:
                raise ValueError(
                    f"annotation database already contains {existing} samples; use a new database"
                )
            connection.executemany(
                """
                INSERT INTO annotation_samples (
                    sample_id, symbol, interval, as_of_time, visible_days, task_kind,
                    model_raw_state, model_stable_state, model_confidence,
                    model_transition_risk, model_payload, created_at
                ) VALUES (
                    :sample_id, :symbol, :interval, :as_of_time, :visible_days, :task_kind,
                    :model_raw_state, :model_stable_state, :model_confidence,
                    :model_transition_risk, :model_payload, :created_at
                )
                """,
                list(samples),
            )

    def sample_count(self) -> int:
        with self._connection() as connection:
            self._create_schema(connection)
            return int(connection.execute("SELECT COUNT(*) FROM annotation_samples").fetchone()[0])

    def add_history_samples(self, results: Iterable[RegimeResult], *, visible_days: int) -> int:
        """Refresh model snapshots for every date while preserving human annotations."""
        samples = build_history_samples(results, visible_days=visible_days)
        with self._connection() as connection:
            self._create_schema(connection)
            before = connection.total_changes
            connection.executemany(
                """
                INSERT INTO annotation_samples (
                    sample_id, symbol, interval, as_of_time, visible_days, task_kind,
                    model_raw_state, model_stable_state, model_confidence,
                    model_transition_risk, model_payload, created_at
                ) VALUES (
                    :sample_id, :symbol, :interval, :as_of_time, :visible_days, :task_kind,
                    :model_raw_state, :model_stable_state, :model_confidence,
                    :model_transition_risk, :model_payload, :created_at
                )
                ON CONFLICT(sample_id) DO UPDATE SET
                    visible_days = excluded.visible_days,
                    model_raw_state = excluded.model_raw_state,
                    model_stable_state = excluded.model_stable_state,
                    model_confidence = excluded.model_confidence,
                    model_transition_risk = excluded.model_transition_risk,
                    model_payload = excluded.model_payload
                """,
                samples,
            )
            return connection.total_changes - before

    def add_daily_live_sample(self, result: RegimeResult, *, visible_days: int) -> None:
        if _result_date(result) < ANNOTATION_START_DATE:
            return
        sample = _sample_row(result, visible_days)
        sample["task_kind"] = "daily_live"
        with self._connection() as connection:
            self._create_schema(connection)
            connection.execute(
                """
                INSERT OR IGNORE INTO annotation_samples (
                    sample_id, symbol, interval, as_of_time, visible_days, task_kind,
                    model_raw_state, model_stable_state, model_confidence,
                    model_transition_risk, model_payload, created_at
                ) VALUES (
                    :sample_id, :symbol, :interval, :as_of_time, :visible_days, :task_kind,
                    :model_raw_state, :model_stable_state, :model_confidence,
                    :model_transition_risk, :model_payload, :created_at
                )
                """,
                sample,
            )
            connection.execute(
                """
                UPDATE annotation_samples
                SET task_kind = 'daily_live'
                WHERE sample_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM annotations
                      WHERE annotations.sample_id = annotation_samples.sample_id
                  )
                """,
                (sample["sample_id"],),
            )

    def next_blind_task(self, annotator: str) -> dict[str, Any] | None:
        name = _validate_person(annotator, "annotator")
        with self._connection() as connection:
            total = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM annotation_samples
                    WHERE substr(as_of_time, 1, 10) >= ?
                    """,
                    (ANNOTATION_START_DATE,),
                ).fetchone()[0]
            )
            completed = int(
                connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM annotations AS annotation
                    JOIN annotation_samples AS sample ON sample.sample_id = annotation.sample_id
                    WHERE annotation.annotator = ?
                      AND annotation.stage = 'blind'
                      AND substr(sample.as_of_time, 1, 10) >= ?
                    """,
                    (name, ANNOTATION_START_DATE),
                ).fetchone()[0]
            )
            row = connection.execute(
                """
                SELECT sample_id, symbol, interval, as_of_time, visible_days, task_kind
                FROM annotation_samples AS sample
                WHERE substr(sample.as_of_time, 1, 10) >= ?
                  AND NOT EXISTS (
                    SELECT 1 FROM annotations AS annotation
                    WHERE annotation.sample_id = sample.sample_id
                    AND annotation.annotator = ? AND annotation.stage = 'blind'
                )
                ORDER BY
                    CASE task_kind
                        WHEN 'daily_live' THEN 0
                        WHEN 'state_balanced' THEN 1
                        WHEN 'boundary' THEN 2
                        WHEN 'transition' THEN 3
                        ELSE 4
                    END,
                    as_of_time
                LIMIT 1
                """,
                (ANNOTATION_START_DATE, name),
            ).fetchone()
        if row is None:
            return None
        task = dict(row)
        task["progress"] = {"completed": completed, "total": total}
        return task

    def task_for_date(self, annotator: str, as_of_date: str) -> dict[str, Any]:
        name = _validate_person(annotator, "annotator")
        date_text = _date_text(as_of_date)
        if date_text < ANNOTATION_START_DATE:
            raise ValueError(f"only dates from {ANNOTATION_START_DATE} UTC can be labeled")
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT sample_id, symbol, interval, as_of_time, visible_days, task_kind
                FROM annotation_samples
                WHERE substr(as_of_time, 1, 10) = ?
                  AND substr(as_of_time, 1, 10) >= ?
                """,
                (date_text, ANNOTATION_START_DATE),
            ).fetchone()
            if row is None:
                raise ValueError("the requested date has no point-in-time computable regime")
            completed = int(
                connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM annotations AS annotation
                    JOIN annotation_samples AS sample ON sample.sample_id = annotation.sample_id
                    WHERE annotation.annotator = ?
                      AND annotation.stage = 'blind'
                      AND substr(sample.as_of_time, 1, 10) >= ?
                    """,
                    (name, ANNOTATION_START_DATE),
                ).fetchone()[0]
            )
            total = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM annotation_samples
                    WHERE substr(as_of_time, 1, 10) >= ?
                    """,
                    (ANNOTATION_START_DATE,),
                ).fetchone()[0]
            )
            already_labeled = connection.execute(
                """
                SELECT 1 FROM annotations
                WHERE sample_id = ? AND annotator = ? AND stage = 'blind'
                """,
                (row["sample_id"], name),
            ).fetchone()
        task = dict(row)
        task["task_kind"] = "historical_direct"
        task["already_labeled"] = already_labeled is not None
        task["progress"] = {"completed": completed, "total": total}
        return task

    def history_overview(self, annotator: str) -> list[dict[str, Any]]:
        """Return all visible dates with model state and compact human-label status."""
        name = _validate_person(annotator, "annotator")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    sample.sample_id,
                    sample.as_of_time,
                    sample.model_raw_state,
                    sample.model_stable_state,
                    sample.model_payload,
                    COUNT(annotation.annotation_id) AS annotation_count,
                    GROUP_CONCAT(annotation.final_state) AS human_states,
                    MAX(CASE WHEN annotation.annotator = ? THEN annotation.final_state END)
                        AS my_state,
                    MAX(adjudication.final_state) AS adjudicated_state,
                    MAX(adjudication.ambiguous) AS adjudication_ambiguous
                FROM annotation_samples AS sample
                LEFT JOIN annotations AS annotation
                    ON annotation.sample_id = sample.sample_id AND annotation.stage = 'blind'
                LEFT JOIN adjudications AS adjudication ON adjudication.sample_id = sample.sample_id
                WHERE substr(sample.as_of_time, 1, 10) >= ?
                GROUP BY sample.sample_id
                ORDER BY sample.as_of_time
                """,
                (name, ANNOTATION_START_DATE),
            ).fetchall()
        overview: list[dict[str, Any]] = []
        for row in rows:
            model_payload = json.loads(row["model_payload"])
            states = sorted(
                {
                    state
                    for state in str(row["human_states"] or "").split(",")
                    if state in VALID_STATES
                }
            )
            overview.append(
                {
                    "sample_id": row["sample_id"],
                    "as_of_time": row["as_of_time"],
                    "model_raw_state": row["model_raw_state"],
                    "model_stable_state": row["model_stable_state"],
                    "model_pending_state": model_payload.get("pending_state"),
                    "model_change_reason": model_payload.get("change_reason"),
                    "model_state_changed": bool(model_payload.get("state_changed")),
                    "annotation_count": int(row["annotation_count"]),
                    "human_states": states,
                    "my_state": row["my_state"],
                    "adjudicated_state": row["adjudicated_state"],
                    "adjudication_ambiguous": bool(row["adjudication_ambiguous"]),
                }
            )
        return overview

    def sample_annotations(self, sample_id: str) -> dict[str, Any]:
        """Read collaborative labels for the selected date without changing them."""
        sample = self.get_sample(sample_id)
        with self._connection() as connection:
            annotations = connection.execute(
                """
                SELECT annotator, final_state, secondary_state, human_confidence,
                    is_transition, transition_start, reason_codes, data_issue,
                    comment, created_at
                FROM annotations
                WHERE sample_id = ? AND stage = 'blind'
                ORDER BY created_at
                """,
                (sample_id,),
            ).fetchall()
            adjudication = connection.execute(
                """
                SELECT reviewer, final_state, ambiguous, note, created_at
                FROM adjudications
                WHERE sample_id = ?
                """,
                (sample_id,),
            ).fetchone()
        return {
            "sample_id": sample["sample_id"],
            "annotations": [dict(item) for item in annotations],
            "adjudication": dict(adjudication) if adjudication else None,
        }

    def get_sample(self, sample_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM annotation_samples WHERE sample_id = ?", (sample_id,)
            ).fetchone()
        if row is None:
            raise ValueError("unknown sample_id")
        sample = dict(row)
        if str(sample["as_of_time"])[:10] < ANNOTATION_START_DATE:
            raise ValueError(f"only dates from {ANNOTATION_START_DATE} UTC can be labeled")
        return sample

    def record_blind_annotation(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        sample = self.get_sample(str(payload.get("sample_id", "")))
        annotator = _validate_person(payload.get("annotator"), "annotator")
        annotation = _normalize_annotation(payload, sample)
        created_at = _utc_now()
        with self._connection() as connection:
            try:
                connection.execute(
                    """
                    INSERT INTO annotations (
                        sample_id, annotator, stage, final_state, secondary_state,
                        human_confidence, is_transition, transition_start, reason_codes,
                        data_issue, comment, created_at
                    ) VALUES (?, ?, 'blind', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sample["sample_id"],
                        annotator,
                        annotation["final_state"],
                        annotation["secondary_state"],
                        annotation["human_confidence"],
                        annotation["is_transition"],
                        annotation["transition_start"],
                        json.dumps(annotation["reason_codes"], ensure_ascii=False),
                        annotation["data_issue"],
                        annotation["comment"],
                        created_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("this annotator has already blind-labeled the sample") from exc
        return {"sample_id": sample["sample_id"], "created_at": created_at}

    def review_after_submission(self, sample_id: str, annotator: str) -> dict[str, Any]:
        name = _validate_person(annotator, "annotator")
        sample = self.get_sample(sample_id)
        with self._connection() as connection:
            own = connection.execute(
                """
                SELECT final_state, secondary_state, human_confidence, is_transition,
                    transition_start, reason_codes, data_issue, comment, created_at
                FROM annotations
                WHERE sample_id = ? AND annotator = ? AND stage = 'blind'
                """,
                (sample_id, name),
            ).fetchone()
            peers = connection.execute(
                """
                SELECT annotator, final_state, secondary_state, human_confidence,
                    is_transition, transition_start, data_issue, created_at
                FROM annotations
                WHERE sample_id = ? AND annotator != ? AND stage = 'blind'
                ORDER BY created_at
                """,
                (sample_id, name),
            ).fetchall()
        if own is None:
            raise ValueError("review is available only after this annotator submits a blind label")
        return {
            "human_annotation": dict(own),
            "other_annotations": [dict(row) for row in peers],
            "model": json.loads(sample["model_payload"]),
        }

    def next_adjudication_task(self) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT sample.*
                FROM annotation_samples AS sample
                JOIN annotations AS annotation ON annotation.sample_id = sample.sample_id
                    AND annotation.stage = 'blind' AND annotation.data_issue = 0
                LEFT JOIN adjudications AS adjudication ON adjudication.sample_id = sample.sample_id
                WHERE adjudication.sample_id IS NULL
                  AND substr(sample.as_of_time, 1, 10) >= ?
                GROUP BY sample.sample_id
                HAVING COUNT(DISTINCT annotation.annotator) >= 2
                   AND COUNT(DISTINCT annotation.final_state) >= 2
                ORDER BY sample.as_of_time
                LIMIT 1
                """,
                (ANNOTATION_START_DATE,),
            ).fetchone()
            if row is None:
                return None
            labels = connection.execute(
                """
                SELECT annotator, final_state, secondary_state, human_confidence,
                    is_transition, reason_codes
                FROM annotations
                WHERE sample_id = ? AND stage = 'blind'
                ORDER BY created_at
                """,
                (row["sample_id"],),
            ).fetchall()
        task = dict(row)
        task["blind_labels"] = [dict(label) for label in labels]
        return task

    def record_adjudication(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        sample = self.get_sample(str(payload.get("sample_id", "")))
        reviewer = _validate_person(payload.get("reviewer"), "reviewer")
        ambiguous = bool(payload.get("ambiguous", False))
        final_state = None if ambiguous else payload.get("final_state")
        if final_state is not None and final_state not in VALID_STATES:
            raise ValueError("final_state must be one of the six production states")
        if final_state is None and not ambiguous:
            raise ValueError("choose final_state or mark the sample ambiguous")
        note = str(payload.get("note", "")).strip()
        if len(note) > 500:
            raise ValueError("note must be at most 500 characters")
        created_at = _utc_now()
        with self._connection() as connection:
            try:
                connection.execute(
                    """
                    INSERT INTO adjudications (
                        sample_id, reviewer, final_state, ambiguous, note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (sample["sample_id"], reviewer, final_state, int(ambiguous), note, created_at),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("this sample has already been adjudicated") from exc
        return {"sample_id": sample["sample_id"], "created_at": created_at}

    def segment_annotation_set(self, annotator: str) -> dict[str, Any] | None:
        """Return one user's persisted block draft, if it has been saved."""
        name = _validate_person(annotator, "annotator")
        with self._connection() as connection:
            self._create_schema(connection)
            row = connection.execute(
                """
                SELECT annotator, base_algorithm_version, base_calculation_version,
                    revision, created_at, updated_at
                FROM regime_annotation_sets
                WHERE annotator = ?
                """,
                (name,),
            ).fetchone()
            if row is None:
                return None
            segments = connection.execute(
                """
                SELECT segment_id, segment_order, start_date, end_date, state, source,
                    created_at, updated_at
                FROM regime_annotation_segments
                WHERE annotator = ?
                ORDER BY segment_order
                """,
                (name,),
            ).fetchall()
        return {**dict(row), "segments": [dict(segment) for segment in segments]}

    def other_segment_annotation_sets(self, annotator: str) -> list[dict[str, Any]]:
        """Return saved block drafts belonging to other users as read-only data."""
        name = _validate_person(annotator, "annotator")
        with self._connection() as connection:
            self._create_schema(connection)
            rows = connection.execute(
                """
                SELECT annotator, base_algorithm_version, base_calculation_version,
                    revision, created_at, updated_at
                FROM regime_annotation_sets
                WHERE annotator != ?
                ORDER BY updated_at DESC, annotator
                """,
                (name,),
            ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                segments = connection.execute(
                    """
                    SELECT segment_id, segment_order, start_date, end_date, state, source,
                        created_at, updated_at
                    FROM regime_annotation_segments
                    WHERE annotator = ?
                    ORDER BY segment_order
                    """,
                    (row["annotator"],),
                ).fetchall()
                result.append({**dict(row), "segments": [dict(item) for item in segments]})
        return result

    def save_segment_annotation_set(
        self,
        *,
        annotator: str,
        expected_revision: int,
        base_algorithm_version: str,
        base_calculation_version: str,
        segments: Iterable[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Atomically replace one user's block draft with optimistic locking."""
        name = _validate_person(annotator, "annotator")
        try:
            revision = int(expected_revision)
        except (TypeError, ValueError) as exc:
            raise ValueError("expected_revision must be an integer") from exc
        if revision < 0:
            raise ValueError("expected_revision cannot be negative")
        algorithm_version = str(base_algorithm_version).strip().lower()
        calculation_version = str(base_calculation_version).strip()
        if algorithm_version not in {"v3", "v7"}:
            raise ValueError("block annotations must use a V3 or V7 system draft")
        if not calculation_version or len(calculation_version) > 80:
            raise ValueError("base_calculation_version is required")
        normalized = _normalize_segments(segments)
        now = _utc_now()

        with self._connection() as connection:
            self._create_schema(connection)
            current = connection.execute(
                "SELECT revision FROM regime_annotation_sets WHERE annotator = ?", (name,)
            ).fetchone()
            current_revision = int(current["revision"]) if current else 0
            if current_revision != revision:
                raise AnnotationRevisionConflict(
                    f"标注稿已被更新（当前修订号 {current_revision}），请重新加载后再保存"
                )
            next_revision = current_revision + 1
            if current is None:
                connection.execute(
                    """
                    INSERT INTO regime_annotation_sets (
                        annotator, base_algorithm_version, base_calculation_version,
                        revision, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        algorithm_version,
                        calculation_version,
                        next_revision,
                        now,
                        now,
                    ),
                )
            else:
                connection.execute(
                    """
                    UPDATE regime_annotation_sets
                    SET base_algorithm_version = ?, base_calculation_version = ?,
                        revision = ?, updated_at = ?
                    WHERE annotator = ?
                    """,
                    (algorithm_version, calculation_version, next_revision, now, name),
                )
                connection.execute(
                    "DELETE FROM regime_annotation_segments WHERE annotator = ?", (name,)
                )
            connection.executemany(
                """
                INSERT INTO regime_annotation_segments (
                    annotator, segment_order, start_date, end_date, state, source,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        name,
                        index,
                        segment["start_date"],
                        segment["end_date"],
                        segment["state"],
                        segment["source"],
                        now,
                        now,
                    )
                    for index, segment in enumerate(normalized)
                ],
            )
        saved = self.segment_annotation_set(name)
        if saved is None:  # pragma: no cover - transaction guarantees this row
            raise RuntimeError("saved segment annotation set is unavailable")
        return saved

    def delete_segment_annotation_set(
        self, *, annotator: str, expected_revision: int
    ) -> dict[str, Any]:
        """Delete one saved block draft with optimistic revision checking."""
        name = _validate_person(annotator, "annotator")
        try:
            revision = int(expected_revision)
        except (TypeError, ValueError) as exc:
            raise ValueError("expected_revision must be an integer") from exc
        if revision < 0:
            raise ValueError("expected_revision cannot be negative")

        with self._connection() as connection:
            self._create_schema(connection)
            current = connection.execute(
                "SELECT revision FROM regime_annotation_sets WHERE annotator = ?", (name,)
            ).fetchone()
            if current is None:
                raise ValueError("saved block annotation does not exist")
            current_revision = int(current["revision"])
            if current_revision != revision:
                raise AnnotationRevisionConflict(
                    f"标注稿已被更新（当前修订号 {current_revision}），请重新加载后再删除"
                )
            segment_count = int(
                connection.execute(
                    "SELECT COUNT(*) FROM regime_annotation_segments WHERE annotator = ?",
                    (name,),
                ).fetchone()[0]
            )
            connection.execute("DELETE FROM regime_annotation_sets WHERE annotator = ?", (name,))
        return {
            "annotator": name,
            "deleted_revision": current_revision,
            "deleted_segments": segment_count,
        }

    def export_frame(self) -> pd.DataFrame:
        with self._connection() as connection:
            return pd.read_sql_query(
                """
                SELECT
                    sample.sample_id, sample.symbol, sample.interval, sample.as_of_time,
                    sample.visible_days, sample.task_kind, sample.model_raw_state,
                    sample.model_stable_state, sample.model_confidence,
                    sample.model_transition_risk, sample.model_payload,
                    annotation.annotator, annotation.final_state AS blind_state,
                    annotation.secondary_state, annotation.human_confidence,
                    annotation.is_transition, annotation.transition_start,
                    annotation.reason_codes, annotation.data_issue, annotation.comment,
                    annotation.created_at AS annotated_at,
                    adjudication.reviewer, adjudication.final_state AS adjudicated_state,
                    adjudication.ambiguous AS adjudication_ambiguous,
                    adjudication.note AS adjudication_note,
                    adjudication.created_at AS adjudicated_at
                FROM annotation_samples AS sample
                LEFT JOIN annotations AS annotation
                    ON annotation.sample_id = sample.sample_id AND annotation.stage = 'blind'
                LEFT JOIN adjudications AS adjudication ON adjudication.sample_id = sample.sample_id
                WHERE substr(sample.as_of_time, 1, 10) >= ?
                ORDER BY sample.as_of_time, annotation.annotator
                """,
                connection,
                params=(ANNOTATION_START_DATE,),
            )

    def evaluate(self) -> dict[str, Any]:
        exported = self.export_frame()
        golden = _golden_labels(exported)
        if golden.empty:
            return {"golden_samples": 0, "message": "no consensus labels are available"}
        truth = golden["gold_state"].tolist()
        predicted = golden["model_stable_state"].tolist()
        return {
            "golden_samples": len(golden),
            "exact_accuracy": round(float(np.mean(np.equal(truth, predicted))), 6),
            "macro_f1": round(_macro_f1(truth, predicted), 6),
            "direction_accuracy": round(
                float(
                    np.mean(
                        [
                            _direction(item) == _direction(predicted[i])
                            for i, item in enumerate(truth)
                        ]
                    )
                ),
                6,
            ),
            "confusion_matrix": _confusion_matrix(truth, predicted),
        }

    def stats(self, annotator: str | None = None) -> dict[str, int]:
        with self._connection() as connection:
            payload = {
                "samples": int(
                    connection.execute(
                        """
                        SELECT COUNT(*) FROM annotation_samples
                        WHERE substr(as_of_time, 1, 10) >= ?
                        """,
                        (ANNOTATION_START_DATE,),
                    ).fetchone()[0]
                ),
                "blind_annotations": int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM annotations AS annotation
                        JOIN annotation_samples AS sample ON sample.sample_id = annotation.sample_id
                        WHERE annotation.stage = 'blind'
                          AND substr(sample.as_of_time, 1, 10) >= ?
                        """,
                        (ANNOTATION_START_DATE,),
                    ).fetchone()[0]
                ),
                "adjudicated": int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM adjudications AS adjudication
                        JOIN annotation_samples AS sample
                            ON sample.sample_id = adjudication.sample_id
                        WHERE substr(sample.as_of_time, 1, 10) >= ?
                        """,
                        (ANNOTATION_START_DATE,),
                    ).fetchone()[0]
                ),
            }
            payload["disagreements"] = int(
                connection.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT annotation.sample_id
                        FROM annotations AS annotation
                        JOIN annotation_samples AS sample ON sample.sample_id = annotation.sample_id
                        WHERE annotation.stage = 'blind'
                          AND annotation.data_issue = 0
                          AND substr(sample.as_of_time, 1, 10) >= ?
                        GROUP BY annotation.sample_id
                        HAVING COUNT(DISTINCT annotation.annotator) >= 2
                           AND COUNT(DISTINCT annotation.final_state) >= 2
                    )
                    """,
                    (ANNOTATION_START_DATE,),
                ).fetchone()[0]
            )
            if annotator:
                name = _validate_person(annotator, "annotator")
                payload["my_completed"] = int(
                    connection.execute(
                        """
                        SELECT COUNT(*)
                        FROM annotations AS annotation
                        JOIN annotation_samples AS sample ON sample.sample_id = annotation.sample_id
                        WHERE annotation.annotator = ?
                          AND annotation.stage = 'blind'
                          AND substr(sample.as_of_time, 1, 10) >= ?
                        """,
                        (name, ANNOTATION_START_DATE),
                    ).fetchone()[0]
                )
        return payload

    def _connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS annotation_samples (
                sample_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                interval TEXT NOT NULL,
                as_of_time TEXT NOT NULL,
                visible_days INTEGER NOT NULL,
                task_kind TEXT NOT NULL,
                model_raw_state TEXT NOT NULL,
                model_stable_state TEXT NOT NULL,
                model_confidence REAL NOT NULL,
                model_transition_risk REAL NOT NULL,
                model_payload TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS annotations (
                annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_id TEXT NOT NULL REFERENCES annotation_samples(sample_id),
                annotator TEXT NOT NULL,
                stage TEXT NOT NULL,
                final_state TEXT,
                secondary_state TEXT,
                human_confidence TEXT NOT NULL,
                is_transition INTEGER NOT NULL,
                transition_start TEXT,
                reason_codes TEXT NOT NULL,
                data_issue INTEGER NOT NULL,
                comment TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(sample_id, annotator, stage)
            );
            CREATE TABLE IF NOT EXISTS adjudications (
                sample_id TEXT PRIMARY KEY REFERENCES annotation_samples(sample_id),
                reviewer TEXT NOT NULL,
                final_state TEXT,
                ambiguous INTEGER NOT NULL,
                note TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS regime_annotation_sets (
                annotator TEXT PRIMARY KEY,
                base_algorithm_version TEXT NOT NULL,
                base_calculation_version TEXT NOT NULL,
                revision INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS regime_annotation_segments (
                segment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                annotator TEXT NOT NULL REFERENCES regime_annotation_sets(annotator)
                    ON DELETE CASCADE,
                segment_order INTEGER NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                state TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(annotator, segment_order),
                CHECK(start_date <= end_date)
            );
            CREATE INDEX IF NOT EXISTS idx_annotations_annotator_stage
                ON annotations(annotator, stage, sample_id);
            CREATE INDEX IF NOT EXISTS idx_annotation_samples_as_of_time
                ON annotation_samples(as_of_time);
            CREATE INDEX IF NOT EXISTS idx_regime_annotation_segments_annotator_dates
                ON regime_annotation_segments(annotator, start_date, end_date);
            """
        )


def _sample_row(result: RegimeResult, visible_days: int) -> dict[str, Any]:
    payload = result.to_dict()
    as_of_time = str(payload["as_of_time"])
    return {
        "sample_id": f"{payload['symbol']}-{payload['interval']}-{as_of_time[:10]}",
        "symbol": payload["symbol"],
        "interval": payload["interval"],
        "as_of_time": as_of_time,
        "visible_days": visible_days,
        "task_kind": "",
        "model_raw_state": payload["raw_state"],
        "model_stable_state": payload["stable_state"],
        "model_confidence": float(payload["confidence"]),
        "model_transition_risk": float(payload["transition_risk"]),
        "model_state_changed": bool(payload["state_changed"]),
        "model_payload": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        "created_at": _utc_now(),
    }


def _result_date(result: RegimeResult) -> str:
    return _timestamp_text(result.as_of_time)[:10]


def _normalize_annotation(payload: Mapping[str, Any], sample: Mapping[str, Any]) -> dict[str, Any]:
    data_issue = bool(payload.get("data_issue", False))
    direction = str(payload.get("direction", "")).upper()
    style = str(payload.get("style", "")).upper()
    if data_issue:
        final_state = None
        secondary_state = None
    else:
        if direction not in VALID_DIRECTIONS:
            raise ValueError("direction must be UP, FLAT, or DOWN")
        final_state = state_from_components(direction, style)
        secondary_state = payload.get("secondary_state") or None
        if secondary_state is not None and secondary_state not in VALID_STATES:
            raise ValueError("secondary_state must be one of the six production states")
        if secondary_state == final_state:
            raise ValueError("secondary_state must differ from final_state")
    human_confidence = str(payload.get("human_confidence", "")).upper()
    if human_confidence not in VALID_HUMAN_CONFIDENCE:
        raise ValueError("human_confidence must be CLEAR or UNCERTAIN")
    if human_confidence == "CLEAR" and secondary_state is not None:
        raise ValueError("secondary_state is allowed only when the label is uncertain")

    is_transition = bool(payload.get("is_transition", False))
    transition_start = payload.get("transition_start") or None
    if transition_start is not None:
        transition_time = _parse_timestamp(transition_start)
        if transition_time > _parse_timestamp(sample["as_of_time"]):
            raise ValueError("transition_start cannot be after as_of_time")
        transition_start = _timestamp_text(transition_time)
    if is_transition and transition_start is None:
        raise ValueError("transition_start is required when is_transition is true")
    if not is_transition:
        transition_start = None

    reason_codes = payload.get("reason_codes", [])
    if not isinstance(reason_codes, list) or not all(
        isinstance(item, str) for item in reason_codes
    ):
        raise ValueError("reason_codes must be a list of strings")
    unknown = set(reason_codes) - VALID_REASON_CODES
    if unknown:
        raise ValueError(f"unsupported reason_codes: {sorted(unknown)}")
    comment = str(payload.get("comment", "")).strip()
    if len(comment) > 500:
        raise ValueError("comment must be at most 500 characters")
    return {
        "final_state": final_state,
        "secondary_state": secondary_state,
        "human_confidence": human_confidence,
        "is_transition": int(is_transition),
        "transition_start": transition_start,
        "reason_codes": sorted(set(reason_codes)),
        "data_issue": int(data_issue),
        "comment": comment,
    }


def _normalize_segments(segments: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    if isinstance(segments, (str, bytes, Mapping)):
        raise ValueError("segments must be a list of block objects")
    normalized: list[dict[str, str]] = []
    for segment in segments:
        if not isinstance(segment, Mapping):
            raise ValueError("each segment must be an object")
        start_date = _date_text(segment.get("start_date"))
        end_date = _date_text(segment.get("end_date"))
        if start_date > end_date:
            raise ValueError("segment start_date cannot be after end_date")
        state = str(segment.get("state", "")).upper()
        if state not in VALID_STATES:
            raise ValueError("segment state must be one of the six production states")
        source = str(segment.get("source", "HUMAN_EDIT")).upper()
        if source not in VALID_SEGMENT_SOURCES:
            raise ValueError("segment source is unsupported")
        normalized.append(
            {
                "start_date": start_date,
                "end_date": end_date,
                "state": state,
                "source": source,
            }
        )
    normalized.sort(key=lambda item: (item["start_date"], item["end_date"]))
    for previous, current in zip(normalized, normalized[1:], strict=False):
        if current["start_date"] <= previous["end_date"]:
            raise ValueError("segment date ranges cannot overlap")
    return normalized


def _golden_labels(exported: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, group in exported.groupby("sample_id", sort=False):
        first = group.iloc[0]
        adjudicated = first["adjudicated_state"]
        ambiguous = bool(first["adjudication_ambiguous"])
        if pd.isna(first["adjudication_ambiguous"]):
            ambiguous = False
        states = [item for item in group["blind_state"].dropna().tolist() if item in VALID_STATES]
        gold_state = None
        if isinstance(adjudicated, str) and adjudicated in VALID_STATES and not ambiguous:
            gold_state = adjudicated
        elif len(states) >= 2 and len(set(states)) == 1:
            gold_state = states[0]
        if gold_state is not None:
            rows.append(
                {
                    "sample_id": first["sample_id"],
                    "gold_state": gold_state,
                    "model_stable_state": first["model_stable_state"],
                }
            )
    return pd.DataFrame(rows)


def _macro_f1(truth: list[str], predicted: list[str]) -> float:
    scores: list[float] = []
    for state in sorted(VALID_STATES):
        tp = sum(
            actual == state and guess == state
            for actual, guess in zip(truth, predicted, strict=True)
        )
        fp = sum(
            actual != state and guess == state
            for actual, guess in zip(truth, predicted, strict=True)
        )
        fn = sum(
            actual == state and guess != state
            for actual, guess in zip(truth, predicted, strict=True)
        )
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return float(np.mean(scores))


def _confusion_matrix(truth: list[str], predicted: list[str]) -> dict[str, dict[str, int]]:
    matrix = {state: {guess: 0 for guess in sorted(VALID_STATES)} for state in sorted(VALID_STATES)}
    for actual, guess in zip(truth, predicted, strict=True):
        matrix[actual][guess] += 1
    return matrix


def _direction(state: str) -> str:
    if state.endswith("_UP"):
        return "UP"
    if state.endswith("_DOWN"):
        return "DOWN"
    return "FLAT"


def _validate_person(value: Any, field: str) -> str:
    name = str(value or "").strip()
    if not name or len(name) > 80:
        raise ValueError(f"{field} must contain 1 to 80 characters")
    return name


def _parse_timestamp(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _date_text(value: str) -> str:
    try:
        return _parse_timestamp(value).date().isoformat()
    except (TypeError, ValueError) as exc:
        raise ValueError("as_of_date must use YYYY-MM-DD") from exc


def _timestamp_text(value: Any) -> str:
    return _parse_timestamp(value).isoformat().replace("+00:00", "Z")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _count_by(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row[key])
        counts[value] = counts.get(value, 0) + 1
    return counts
