from __future__ import annotations

import json
import unittest
from collections import deque
from typing import Any

from pydantic import SecretStr

from app.core.http import WebhookBodyLimitMiddleware
from app.main import health, settings


class HealthyStore:
    async def is_healthy(self) -> bool:
        return True


class ReadyDetector:
    is_ready = True


class DeploymentHealthTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_webhook_secret_reports_degraded_health(self) -> None:
        previous_secret = settings.helius_webhook_secret
        settings.helius_webhook_secret = SecretStr("")
        try:
            response = await health(HealthyStore(), ReadyDetector())
        finally:
            settings.helius_webhook_secret = previous_secret

        content = json.loads(response.body)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(content["status"], "degraded")
        self.assertFalse(content["webhook_secret_configured"])


class WebhookBodyLimitTests(unittest.IsolatedAsyncioTestCase):
    async def _request(
        self,
        body_chunks: list[bytes],
        *,
        content_length: int | None = None,
        max_bytes: int = 16,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        received_bodies: list[bytes] = []

        async def downstream(scope: Any, receive: Any, send: Any) -> None:
            body = b""
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    break
                body += message.get("body", b"")
                if not message.get("more_body", False):
                    break
            received_bodies.append(body)
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": b"ok",
                }
            )

        middleware = WebhookBodyLimitMiddleware(
            downstream,
            max_bytes=max_bytes,
        )
        headers = []
        if content_length is not None:
            headers.append(
                (b"content-length", str(content_length).encode("ascii"))
            )
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/webhook",
            "headers": headers,
        }
        pending = deque(
            {
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(body_chunks) - 1,
            }
            for index, chunk in enumerate(body_chunks)
        )
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return pending.popleft()

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        await middleware(scope, receive, send)
        return sent, received_bodies

    async def test_rejects_oversized_content_length(self) -> None:
        sent, received_bodies = await self._request(
            [b"{}"],
            content_length=100,
        )

        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(received_bodies, [])

    async def test_rejects_oversized_streamed_body(self) -> None:
        sent, received_bodies = await self._request([b"12345678", b"901234567"])

        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(received_bodies, [])

    async def test_replays_body_within_limit(self) -> None:
        sent, received_bodies = await self._request([b'{"ok":', b"true}"])

        self.assertEqual(sent[0]["status"], 200)
        self.assertEqual(received_bodies, [b'{"ok":true}'])
