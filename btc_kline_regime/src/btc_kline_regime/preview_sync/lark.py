from __future__ import annotations

import json
import os
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class LarkNotificationError(RuntimeError):
    pass


@dataclass(frozen=True)
class LarkNotificationSettings:
    app_id: str
    app_secret: str
    chat_id: str
    domain: str = "https://open.larksuite.com"

    def validate(self) -> None:
        if not self.app_id or not self.app_secret:
            raise ValueError("Lark app credentials are required")
        if not self.chat_id:
            raise ValueError("lark.chat_id is required")


def load_lark_notification_settings(path: str | Path) -> LarkNotificationSettings:
    with Path(path).open("rb") as handle:
        raw = tomllib.load(handle)
    section = raw.get("lark")
    if not isinstance(section, dict):
        raise ValueError("notification config must contain a [lark] section")
    app_id_env = str(section.get("app_id_env", "LARK_APP_ID"))
    app_secret_env = str(section.get("app_secret_env", "LARK_APP_SECRET"))
    chat_id_env = str(section.get("chat_id_env", "LARK_CHAT_ID"))
    settings = LarkNotificationSettings(
        app_id=os.environ.get(app_id_env, "").strip(),
        app_secret=os.environ.get(app_secret_env, "").strip(),
        chat_id=str(section.get("chat_id", "")).strip() or os.environ.get(chat_id_env, "").strip(),
        domain=str(section.get("domain", "https://open.larksuite.com")).rstrip("/"),
    )
    settings.validate()
    return settings


PostJson = Callable[[str, Mapping[str, Any], Mapping[str, str] | None], dict[str, Any]]


class LarkAlgorithmNotifier:
    def __init__(
        self,
        settings: LarkNotificationSettings,
        *,
        post_json: PostJson | None = None,
    ):
        settings.validate()
        self.settings = settings
        self._post_json = post_json or _post_json

    def send_regime_card(self, payload: Mapping[str, Any], *, idempotency_key: str) -> str:
        token_payload = self._post_json(
            f"{self.settings.domain}/open-apis/auth/v3/tenant_access_token/internal",
            {"app_id": self.settings.app_id, "app_secret": self.settings.app_secret},
            None,
        )
        token = token_payload.get("tenant_access_token")
        if not token:
            raise LarkNotificationError("Lark token response did not contain tenant_access_token")
        card = build_algorithm_output_card(payload)
        query = urllib.parse.urlencode({"receive_id_type": "chat_id"})
        message_payload = self._post_json(
            f"{self.settings.domain}/open-apis/im/v1/messages?{query}",
            {
                "receive_id": self.settings.chat_id,
                "msg_type": "interactive",
                "content": json.dumps(card, ensure_ascii=False, separators=(",", ":")),
                "uuid": uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    "btc-kline-regime-v25:" + idempotency_key,
                ).hex,
            },
            {"Authorization": f"Bearer {token}"},
        )
        message_id = (message_payload.get("data") or {}).get("message_id")
        if not message_id:
            raise LarkNotificationError("Lark response did not contain message_id")
        return str(message_id)


def build_algorithm_output_card(payload: Mapping[str, Any]) -> dict[str, Any]:
    state = str(payload["stable_state"])
    label = _STATE_LABELS.get(state, state)
    template = _STATE_TEMPLATES.get(state, "blue")
    preview_score = float(payload.get("preview_direction_score", 0.0))
    preview_move = float(payload.get("preview_move_atr", 0.0))
    daily_change = float(payload.get("daily_change_pct", 0.0))
    ohlc = (
        f"{float(payload['open']):.2f} / {float(payload['high']):.2f} / "
        f"{float(payload['low']):.2f} / {float(payload['close']):.2f}"
    )
    transition = str(payload.get("transition_rule") or "-")
    if payload.get("closed_daily_only"):
        observation = (
            f"**数据口径**：截至 {payload['target_date']} 的完整闭合UTC日K\n"
            f"**最近{payload['range_mean_window']}日振幅/均价**："
            f"{float(payload['range_mean_pct']):.2%}（原始窄宽分界5%）\n"
        )
    else:
        observation = (
            f"**11小时预览**：方向分 {preview_score:+.1f}，"
            f"位移 {preview_move:+.2f} ATR\n"
        )
    content = (
        f"**\u6807\u7b7e\u65e5\u671f**\uff1a{payload['target_date']} (UTC)\n"
        f"**\u7b97\u6cd5\u5f62\u6001**\uff1a{label}\n"
        f"**OHLC**\uff1a{ohlc}\n"
        f"**\u65e5\u6da8\u8dcc\u5e45**\uff1a{daily_change:+.2f}%\n"
        f"{observation}"
        f"**算法版本**：{payload['calculation_version']}\n"
        f"**\u72b6\u6001\u5207\u6362\u89c4\u5219**\uff1a{transition}\n"
        f"**\u660e\u7ec6\u8868**\uff1a{payload.get('detailed_table', '-')}\n"
        f"**\u7a33\u5b9a\u8868\u5b57\u6bb5**\uff1a{payload['algorithm_column']}\n\n"
        "\u672c\u5361\u7247\u662fV2.5\u7b97\u6cd5\u7ed3\u679c\uff0c"
        "\u4e0d\u4fee\u6539\u4eba\u5de5\u6807\u7b7e\u3002"
    )
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": template,
            "title": {
                "tag": "plain_text",
                "content": f"BTC \u65e5K\u5f62\u6001\u7b97\u6cd5\u8f93\u51fa - {label}",
            },
        },
        "elements": [
            {"tag": "div", "text": {"tag": "lark_md", "content": content}},
        ],
    }


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str] | None,
) -> dict[str, Any]:
    request_headers = {"Content-Type": "application/json; charset=utf-8"}
    request_headers.update(headers or {})
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise LarkNotificationError(f"Lark HTTP {exc.code}: {body[:500]}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise LarkNotificationError(f"Lark request failed: {exc}") from exc
    if response_payload.get("code") != 0:
        raise LarkNotificationError(
            f"Lark API failed: code={response_payload.get('code')}, "
            f"msg={response_payload.get('msg')}"
        )
    return response_payload


_STATE_LABELS = {
    "UNILATERAL_UP": "\u5355\u8fb9\u4e0a\u6da8",
    "CHOPPY_UP": "\u9707\u8361\u4e0a\u6da8",
    "NARROW_RANGE": "\u7a84\u5e45\u9707\u8361",
    "WIDE_RANGE": "\u5bbd\u5e45\u9707\u8361",
    "UNILATERAL_DOWN": "\u5355\u8fb9\u4e0b\u8dcc",
    "CHOPPY_DOWN": "\u9707\u8361\u4e0b\u8dcc",
}

_STATE_TEMPLATES = {
    "UNILATERAL_UP": "green",
    "CHOPPY_UP": "turquoise",
    "NARROW_RANGE": "blue",
    "WIDE_RANGE": "purple",
    "UNILATERAL_DOWN": "red",
    "CHOPPY_DOWN": "orange",
}
