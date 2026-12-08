from __future__ import annotations

import argparse
from pathlib import Path

from btc_kline_regime.calculation.binance import (
    download_spot_hourly_klines,
    save_binance_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download closed Binance spot hourly K-lines")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = download_spot_hourly_klines(
        symbol=args.symbol,
        start=args.start,
        end=args.end,
    )
    path = save_binance_csv(frame, args.output)
    print(f"saved {len(frame)} closed hourly bars to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
