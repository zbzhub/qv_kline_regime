from __future__ import annotations

import argparse
import json
import tomllib
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


def check_status(payload, *, now, max_age_hours=26.0, schedule=None, grace_hours=2.0):
    if payload.get("status") != "ok":
        raise ValueError("latest regime sync did not finish successfully")
    finished_at = datetime.fromisoformat(str(payload["finished_at"]).replace("Z", "+00:00"))
    age_hours = (now - finished_at.astimezone(UTC)).total_seconds() / 3600
    if age_hours < 0:
        raise ValueError("latest regime sync has a future completion time")
    if schedule is None:
        if age_hours > max_age_hours:
            raise ValueError(f"latest regime sync is stale: {age_hours:.2f} hours")
        return

    local_now = now.astimezone(ZoneInfo(schedule["timezone"]))
    due = datetime.combine(
        local_now.date(), time.fromisoformat(schedule["daily_time"]), tzinfo=local_now.tzinfo
    )
    if local_now < due + timedelta(hours=grace_hours):
        due -= timedelta(days=1)
    required_target = due.date() - timedelta(days=1)
    target = date.fromisoformat(payload["target_date"])
    if target < required_target:
        raise ValueError(f"latest regime target is stale: {target}, required {required_target}")
    if target >= now.astimezone(UTC).date():
        raise ValueError("latest regime target is not a closed UTC day")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check daily regime sync status freshness")
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--max-age-hours", type=float, default=26.0)
    parser.add_argument("--schedule-config", type=Path)
    parser.add_argument("--grace-hours", type=float, default=2.0)
    args = parser.parse_args()
    payload = json.loads(args.status_file.read_text(encoding="utf-8"))
    schedule = None
    if args.schedule_config:
        with args.schedule_config.open("rb") as handle:
            schedule = tomllib.load(handle)["schedule"]
    try:
        check_status(
            payload, now=datetime.now(UTC), max_age_hours=args.max_age_hours,
            schedule=schedule, grace_hours=args.grace_hours,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
