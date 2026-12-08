from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import lark_oapi as lark
from lark_oapi.event.callback.model.p2_card_action_trigger import (
    P2CardActionTriggerResponse,
)
from lark_oapi.ws import Client as WSClient

from .config import load_database_settings, load_service_settings
from .database import WorkflowRepository
from .lark_api import LarkApi
from .models import LabelType
from .scheduler import DailyScheduler, status_is_healthy
from .service import DailyLabelService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BTC daily K-line Lark labeling service")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("serve", "migrate", "send-once", "send-test-card"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--database-config", required=True)
        subparser.add_argument("--service-config", required=True)
        if command == "serve":
            subparser.add_argument("--runtime-dir", default="/app/runtime")
        if command == "send-once":
            subparser.add_argument("--date", type=date.fromisoformat)
            subparser.add_argument(
                "--label-type",
                choices=[item.value for item in LabelType],
                default=LabelType.PAST_7D.value,
            )
    health = subparsers.add_parser("health")
    health.add_argument("--status-file", required=True)
    health.add_argument("--max-age-seconds", type=int, default=180)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    args = build_parser().parse_args(argv)
    if args.command == "health":
        return 0 if status_is_healthy(args.status_file, max_age_seconds=args.max_age_seconds) else 1

    database = load_database_settings(args.database_config)
    settings = load_service_settings(args.service_config)
    repository = WorkflowRepository(database)
    repository.migrate()
    api = LarkApi(settings.lark)
    service = DailyLabelService(repository, api)

    if args.command == "migrate":
        return 0
    if args.command == "send-once":
        workflow = service.ensure_daily_card(LabelType(args.label_type), args.date)
        return 0 if workflow else 2
    if args.command == "send-test-card":
        message_id = service.send_connection_test_card()
        logging.getLogger(__name__).info("connection test card sent: %s", message_id)
        return 0
    return _serve(service, settings, args.runtime_dir)


def _serve(service: DailyLabelService, settings, runtime_dir: str) -> int:
    scheduler = DailyScheduler(
        service,
        settings.schedule,
        status_path=Path(runtime_dir) / "status.json",
    )
    scheduler.start()

    def on_card(data):
        return P2CardActionTriggerResponse(service.handle_sdk_callback(data))

    handler = (
        lark.EventDispatcherHandler.builder("", "").register_p2_card_action_trigger(on_card).build()
    )
    client = WSClient(
        app_id=settings.lark.app_id,
        app_secret=settings.lark.app_secret,
        event_handler=handler,
        domain=settings.lark.domain,
    )
    logging.getLogger(__name__).info("starting Lark long-connection client")
    try:
        client.start()
    finally:
        scheduler.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
