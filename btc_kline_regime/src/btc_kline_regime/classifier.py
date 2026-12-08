"""Backward-compatible import path for the raw classifier."""

from .calculation import classifier as _implementation

__all__ = tuple(name for name in dir(_implementation) if not name.startswith("_"))


def __getattr__(name: str):
    return getattr(_implementation, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_implementation)))
