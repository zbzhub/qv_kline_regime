import json

import httpx

from daily_labeler.config import LarkSettings
from daily_labeler.lark_api import LarkApi


def test_lark_api_sends_utf8_card_with_idempotency_uuid():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path.endswith("tenant_access_token/internal"):
            return httpx.Response(
                200,
                json={"code": 0, "tenant_access_token": "token", "expire": 7200},
            )
        return httpx.Response(
            200,
            json={"code": 0, "msg": "success", "data": {"message_id": "om_test"}},
        )

    api = LarkApi(
        LarkSettings("cli_test", "secret", "oc_test", "ou_evan", "ou_mars"),
        transport=httpx.MockTransport(handler),
    )

    message_id = api.send_card(
        {"header": {"title": {"content": "\u9707\u8361\u4e0a\u6da8"}}},
        idempotency_key="initial-card:1",
    )

    body = json.loads(requests[1].content)
    card = json.loads(body["content"])
    assert message_id == "om_test"
    assert body["receive_id"] == "oc_test"
    assert len(body["uuid"]) == 32
    assert card["header"]["title"]["content"] == "\u9707\u8361\u4e0a\u6da8"
