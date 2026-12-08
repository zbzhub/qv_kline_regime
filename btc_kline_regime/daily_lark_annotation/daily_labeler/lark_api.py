from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Sequence
from typing import Any

import httpx

from .config import LarkSettings


class LarkApiError(RuntimeError):
    pass


class LarkApi:
    def __init__(self, settings: LarkSettings, *, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.client = httpx.Client(timeout=15, transport=transport)
        self._token: str | None = None
        self._token_expires_at = 0.0
        self._token_lock = threading.Lock()

    def close(self) -> None:
        self.client.close()

    def send_card(self, card: dict[str, Any], *, idempotency_key: str) -> str:
        return self._send_message(
            "interactive",
            json.dumps(card, ensure_ascii=False, separators=(",", ":")),
            idempotency_key=idempotency_key,
        )

    def send_post(
        self,
        *,
        title: str,
        content: Sequence[dict[str, str]],
        idempotency_key: str,
    ) -> str:
        post = {"zh_cn": {"title": title, "content": [list(content)]}}
        return self._send_message(
            "post",
            json.dumps(post, ensure_ascii=False, separators=(",", ":")),
            idempotency_key=idempotency_key,
        )

    def _send_message(self, msg_type: str, content: str, *, idempotency_key: str) -> str:
        response = self.client.post(
            f"{self.settings.domain}/open-apis/im/v1/messages",
            params={"receive_id_type": "chat_id"},
            headers={"Authorization": f"Bearer {self._tenant_token()}"},
            json={
                "receive_id": self.settings.chat_id,
                "msg_type": msg_type,
                "content": content,
                "uuid": _message_uuid(idempotency_key),
            },
        )
        payload = _response_payload(response)
        message_id = (payload.get("data") or {}).get("message_id")
        if not message_id:
            raise LarkApiError("Lark response did not contain message_id")
        return str(message_id)

    def _tenant_token(self) -> str:
        with self._token_lock:
            if self._token and time.monotonic() < self._token_expires_at:
                return self._token
            response = self.client.post(
                f"{self.settings.domain}/open-apis/auth/v3/tenant_access_token/internal",
                json={
                    "app_id": self.settings.app_id,
                    "app_secret": self.settings.app_secret,
                },
            )
            payload = _response_payload(response)
            token = payload.get("tenant_access_token")
            if not token:
                raise LarkApiError("Lark token response did not contain tenant_access_token")
            expires = max(int(payload.get("expire", 7200)) - 120, 60)
            self._token = str(token)
            self._token_expires_at = time.monotonic() + expires
            return self._token


def mention(open_id: str) -> dict[str, str]:
    return {"tag": "at", "user_id": open_id}


def text(value: str) -> dict[str, str]:
    return {"tag": "text", "text": value}


def _message_uuid(key: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, "btc-kline-daily-labeler:" + key).hex


def _response_payload(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise LarkApiError(f"Lark returned non-JSON HTTP {response.status_code}") from exc
    if response.status_code >= 400 or payload.get("code") != 0:
        raise LarkApiError(
            f"Lark API failed: http={response.status_code}, "
            f"code={payload.get('code')}, msg={payload.get('msg')}"
        )
    return payload
