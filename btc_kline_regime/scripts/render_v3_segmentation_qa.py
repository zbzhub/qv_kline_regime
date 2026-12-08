from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

STATE_COLORS = {
    "UNILATERAL_UP": "#16835d",
    "CHOPPY_UP": "#72ad69",
    "NARROW_RANGE": "#4f86c6",
    "WIDE_RANGE": "#d6a33d",
    "CHOPPY_DOWN": "#d77870",
    "UNILATERAL_DOWN": "#b93645",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render yearly V3 segmentation QA panels")
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bars = pd.read_csv(args.bars)
    segments = pd.read_csv(args.segments)
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True).dt.tz_localize(None)
    segments["start_time"] = pd.to_datetime(segments["start_time"], utc=True).dt.tz_localize(None)
    segments["end_time"] = pd.to_datetime(segments["end_time"], utc=True).dt.tz_localize(None)
    first_year = max(2016, int(bars["timestamp"].dt.year.min()))
    last_year = int(bars["timestamp"].dt.year.max())
    years = list(range(first_year, last_year + 1))
    figure, axes = plt.subplots(
        len(years),
        1,
        figsize=(18, 2.45 * len(years)),
        constrained_layout=True,
    )
    if len(years) == 1:
        axes = [axes]
    for axis, year in zip(axes, years, strict=True):
        start = pd.Timestamp(year=year, month=1, day=1)
        end = pd.Timestamp(year=year + 1, month=1, day=1)
        shown = bars.loc[bars["timestamp"].between(start, end, inclusive="left")]
        axis.plot(shown["timestamp"], shown["close"], color="#172033", linewidth=1.15)
        visible_segments = segments.loc[
            segments["start_time"].lt(end) & segments["end_time"].ge(start)
        ]
        for segment in visible_segments.itertuples(index=False):
            left = max(segment.start_time, start)
            right = min(segment.end_time + pd.Timedelta(days=1), end)
            axis.axvspan(
                left,
                right,
                color=STATE_COLORS[segment.state],
                alpha=0.19,
                linewidth=0,
            )
        axis.set_yscale("log")
        axis.set_ylabel(str(year), rotation=0, labelpad=28, weight="bold")
        axis.grid(axis="y", color="#dfe5ec", linewidth=0.5)
        axis.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%m月"))
        axis.set_xlim(start, end)
    handles = [
        plt.Line2D([0], [0], color=color, linewidth=9, alpha=0.45, label=state)
        for state, color in STATE_COLORS.items()
    ]
    figure.legend(handles=handles, loc="upper center", ncol=6, frameon=False)
    figure.suptitle("V3.4 hierarchical BTC regime segmentation QA", fontsize=16, weight="bold")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
