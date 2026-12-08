"""Install the idempotent daily regime synchronization cron entry."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

SYNC_MARKER = "# crypto-quant-regime-sync"
KLINE_MARKER = "# crypto-quant-btc-kline-backfill"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stack-root", required=True)
    arguments = parser.parse_args()
    root = Path(arguments.stack_root).resolve()
    if not (root / "compose.yaml").is_file() or not (root / ".env").is_file():
        raise SystemExit("Stack root must contain compose.yaml and .env")
    current_process = subprocess.run(
        ["crontab", "-l"],
        check=False,
        capture_output=True,
        text=True,
    )
    existing = current_process.stdout if current_process.returncode == 0 else ""
    retained = [
        line
        for line in existing.splitlines()
        if SYNC_MARKER not in line and KLINE_MARKER not in line
    ]
    if not any(line.strip().startswith("CRON_TZ=") for line in retained):
        retained.append("CRON_TZ=Asia/Hong_Kong")
    kline_command = (
        f"15 12,14 * * * cd {root} && "
        f"/usr/bin/flock -n {root / 'state/btc-kline-backfill.lock'} "
        "/usr/bin/docker compose --env-file .env --profile jobs "
        "run --rm --no-deps btc-kline-backfill "
        f">> {root / 'state/btc-kline-backfill.log'} 2>&1 {KLINE_MARKER}"
    )
    sync_command = (
        f"15,45 22 * * * cd {root} && "
        f"/usr/bin/flock -n {root / 'state/regime-sync.lock'} "
        "/usr/bin/docker compose --env-file .env --profile jobs "
        "run --rm --no-deps regime-sync "
        f">> {root / 'state/regime-sync.log'} 2>&1 {SYNC_MARKER}"
    )
    retained.extend((kline_command, sync_command))
    content = "\n".join(line for line in retained if line.strip()) + "\n"
    subprocess.run(["crontab", "-"], input=content, text=True, check=True)
    print(kline_command)
    print(sync_command)


if __name__ == "__main__":
    main()
