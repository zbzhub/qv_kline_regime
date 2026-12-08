"""External persistence adapters for calculated K-line regime results."""

from .config import PostgresSettings, load_postgres_settings
from .postgres import (
    RegimeSnapshot,
    build_regime_records,
    fetch_regime_snapshots,
    insert_missing_regime_records,
    upsert_regime_records,
)

__all__ = [
    "PostgresSettings",
    "RegimeSnapshot",
    "build_regime_records",
    "fetch_regime_snapshots",
    "insert_missing_regime_records",
    "load_postgres_settings",
    "upsert_regime_records",
]
