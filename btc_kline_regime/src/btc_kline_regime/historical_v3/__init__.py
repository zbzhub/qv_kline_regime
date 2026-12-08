"""Offline, hindsight-aware full-history K-line regime segmentation."""

from .config import V3Config, load_v3_config
from .data import build_coinbase_binance_composite, download_coinbase_daily_klines
from .engine import V3HistoricalRegimeEngine
from .models import V3HistoryRun, V3Segment
from .reporting import build_v3_segmentation_report

__all__ = [
    "V3Config",
    "V3HistoricalRegimeEngine",
    "V3HistoryRun",
    "V3Segment",
    "build_coinbase_binance_composite",
    "build_v3_segmentation_report",
    "download_coinbase_daily_klines",
    "load_v3_config",
]
