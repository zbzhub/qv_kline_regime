from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PostgresSettings:
    host: str
    port: int
    database: str
    user: str
    password: str
    connect_timeout_seconds: int = 15

    def validate(self) -> None:
        if not self.host:
            raise ValueError("postgres.host is required")
        if not 1 <= self.port <= 65535:
            raise ValueError("postgres.port must be between 1 and 65535")
        if not self.database or not self.user:
            raise ValueError("postgres.database and postgres.user are required")
        if not self.password:
            raise ValueError("postgres password is required")
        if self.connect_timeout_seconds <= 0:
            raise ValueError("postgres.connect_timeout_seconds must be positive")


def load_postgres_settings(path: str | Path) -> PostgresSettings:
    """Load PostgreSQL connectivity from a separately managed TOML file."""
    source = Path(path)
    with source.open("rb") as handle:
        raw = tomllib.load(handle)
    section = raw.get("postgres")
    if not isinstance(section, dict):
        raise ValueError("database config must contain a [postgres] section")
    password = _resolve_password(section)
    settings = PostgresSettings(
        host=str(section.get("host", "")).strip(),
        port=int(section.get("port", 5432)),
        database=str(section.get("database", "")).strip(),
        user=str(section.get("user", "")).strip(),
        password=password,
        connect_timeout_seconds=int(section.get("connect_timeout_seconds", 15)),
    )
    settings.validate()
    return settings


def _resolve_password(section: dict[str, Any]) -> str:
    direct = str(section.get("password", "")).strip()
    if direct:
        return direct
    env_name = str(section.get("password_env", "")).strip()
    return os.environ.get(env_name, "") if env_name else ""
