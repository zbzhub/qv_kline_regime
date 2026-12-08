from __future__ import annotations

import json
import os
import tempfile
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .models import EnvironmentSnapshot


@dataclass(frozen=True)
class WriteResult:
    snapshot_path: Path
    features_path: Path
    latest_path: Path
    skipped: bool


class RunLockedError(RuntimeError):
    """Raised when another process already owns the daily run lock."""


def write_snapshot(
    snapshot: EnvironmentSnapshot,
    output_dir: str | Path,
    *,
    force: bool = False,
) -> WriteResult:
    root = Path(output_dir)
    date = snapshot.as_of_time.strftime("%Y-%m-%d")
    snapshot_path = root / "snapshots" / f"{date}.json"
    features_path = root / "features" / f"{date}.csv"
    latest_path = root / "latest.json"
    if snapshot_path.exists() and not force:
        return WriteResult(snapshot_path, features_path, latest_path, skipped=True)

    payload = json.dumps(snapshot.to_dict(), ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(snapshot_path, payload)
    _atomic_write_csv(features_path, feature_records_frame(snapshot))
    _atomic_write_text(latest_path, payload)
    run_status = {
        "snapshot_id": snapshot.snapshot_id,
        "as_of_time": snapshot.as_of_time.isoformat().replace("+00:00", "Z"),
        "generated_at": snapshot.generated_at.isoformat().replace("+00:00", "Z"),
        "status": "SUCCESS",
        "snapshot_path": str(snapshot_path),
        "features_path": str(features_path),
        "quality_flags": list(snapshot.quality_flags),
    }
    _atomic_write_text(
        root / "runs" / f"{date}.json",
        json.dumps(run_status, ensure_ascii=False, indent=2) + "\n",
    )
    return WriteResult(snapshot_path, features_path, latest_path, skipped=False)


def write_failure_status(
    output_dir: str | Path,
    as_of_time: datetime,
    error: Exception,
) -> Path:
    path = Path(output_dir) / "runs" / f"{as_of_time:%Y-%m-%d}.json"
    payload = {
        "as_of_time": as_of_time.isoformat().replace("+00:00", "Z"),
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "status": "FAILED",
        "error_type": type(error).__name__,
        "error": str(error),
    }
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return path


def feature_records_frame(snapshot: EnvironmentSnapshot) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in snapshot.features:
        row = record.to_dict()
        for field in (
            "raw_value",
            "transformed_value",
            "quality_flags",
            "source_refs",
            "components",
        ):
            row[field] = json.dumps(row[field], ensure_ascii=False, separators=(",", ":"))
        rows.append(row)
    return pd.DataFrame(rows)


class RunLock(AbstractContextManager["RunLock"]):
    def __init__(self, path: str | Path, *, stale_hours: int = 6):
        self.path = Path(path)
        self.stale_after = timedelta(hours=stale_hours)
        self._acquired = False

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._remove_stale_lock()
        payload = json.dumps(
            {"pid": os.getpid(), "created_at": datetime.now(UTC).isoformat()},
            ensure_ascii=False,
        )
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RunLockedError(
                f"another environment feature run holds lock: {self.path}"
            ) from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(payload)
        self._acquired = True
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._acquired:
            self.path.unlink(missing_ok=True)
            self._acquired = False

    def _remove_stale_lock(self) -> None:
        if not self.path.exists():
            return
        modified = datetime.fromtimestamp(self.path.stat().st_mtime, tz=UTC)
        if datetime.now(UTC) - modified > self.stale_after:
            self.path.unlink(missing_ok=True)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
