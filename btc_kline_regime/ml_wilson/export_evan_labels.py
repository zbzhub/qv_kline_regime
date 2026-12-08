#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


REGIMES = {
    "UNILATERAL_UP",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "WIDE_RANGE",
    "CHOPPY_DOWN",
    "UNILATERAL_DOWN",
}


def fetch_payload(url: str) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": "evan-regime-export/1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Annotation API returned a non-object payload")
    return payload


def find_annotator(payload: dict[str, object], annotator: str) -> dict[str, object]:
    candidates: list[dict[str, object]] = []
    mine = payload.get("mine")
    if isinstance(mine, dict):
        candidates.append(mine)
    peers = payload.get("peers", [])
    if isinstance(peers, list):
        candidates.extend(item for item in peers if isinstance(item, dict))
    for candidate in candidates:
        if str(candidate.get("annotator", "")).strip().casefold() == annotator.casefold():
            return candidate
    raise ValueError(f"Annotator {annotator!r} was not returned by the API")


def expand_segments(annotation: dict[str, object]) -> tuple[pd.DataFrame, list[str]]:
    segments = annotation.get("segments", [])
    if not isinstance(segments, list) or not segments:
        raise ValueError("Annotator has no segments")

    normalized: list[dict[str, object]] = []
    for item in segments:
        if not isinstance(item, dict):
            raise TypeError("Segment must be an object")
        state = str(item.get("state", ""))
        if state not in REGIMES:
            raise ValueError(f"Unexpected regime {state!r}")
        start = pd.Timestamp(str(item["start_date"]))
        end = pd.Timestamp(str(item["end_date"]))
        if end < start:
            raise ValueError(f"Segment ends before it starts: {start.date()} to {end.date()}")
        normalized.append({**item, "state": state, "start": start, "end": end})
    normalized.sort(key=lambda item: item["start"])

    rows: list[dict[str, object]] = []
    previous_end: pd.Timestamp | None = None
    gaps: list[str] = []
    revision = int(annotation.get("revision", 0))
    calculation_version = f"evan-r{revision}"
    for segment_id, segment in enumerate(normalized, start=1):
        start = segment["start"]
        end = segment["end"]
        if previous_end is not None:
            if start <= previous_end:
                raise ValueError(f"Overlapping segment begins on {start.date()}")
            missing = pd.date_range(previous_end + pd.Timedelta(days=1), start - pd.Timedelta(days=1))
            gaps.extend(date.strftime("%Y-%m-%d") for date in missing)
        duration = int((end - start).days + 1)
        for date in pd.date_range(start, end, freq="D"):
            rows.append(
                {
                    "as_of_date_utc": date,
                    "symbol": "BTCUSDT",
                    "market": "spot",
                    "interval": "1d",
                    "regime_code": segment["state"],
                    "segment_id": segment_id,
                    "segment_start_date": start,
                    "segment_end_date": end,
                    "segment_duration_days": duration,
                    "annotation_source": str(segment.get("source", "UNKNOWN")),
                    "annotator": str(annotation.get("annotator", "")),
                    "calculation_version": calculation_version,
                    "base_algorithm_version": str(annotation.get("base_algorithm_version", "")),
                    "base_calculation_version": str(annotation.get("base_calculation_version", "")),
                    "hindsight_label": True,
                }
            )
        previous_end = end

    frame = pd.DataFrame(rows)
    if frame["as_of_date_utc"].duplicated().any():
        raise ValueError("Expanded labels contain duplicate dates")
    return frame, gaps


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Evan block annotations as daily labels")
    parser.add_argument("--base-url", required=True, help="Base URL of the annotation service")
    parser.add_argument("--annotator", default="evan")
    parser.add_argument("--algorithm-version", default="v7")
    parser.add_argument(
        "--output",
        default="input/BTCUSDT_EVAN_KLINE_REGIME.csv",
    )
    args = parser.parse_args()

    query = urllib.parse.urlencode(
        {
            "annotator": "codex-evan-training-export",
            "algorithm_version": args.algorithm_version,
        }
    )
    payload = fetch_payload(f"{args.base_url.rstrip('/')}/api/segment-annotations?{query}")
    annotation = find_annotator(payload, args.annotator)
    frame, gaps = expand_segments(annotation)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    print(
        f"Wrote {len(frame)} days in {frame['segment_id'].nunique()} segments to {output.resolve()}"
    )
    print(
        f"Annotator revision={annotation.get('revision')} updated_at={annotation.get('updated_at')} "
        f"range={frame['as_of_date_utc'].min().date()}..{frame['as_of_date_utc'].max().date()}"
    )
    print(f"Missing dates: {gaps if gaps else 'none'}")


if __name__ == "__main__":
    main()
