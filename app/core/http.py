from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class WebhookBodyLimitMiddleware:
    """Reject oversized webhook bodies before FastAPI parses their JSON."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_bytes: int,
        path: str = "/webhook",
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.path = path

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != self.path
        ):
            await self.app(scope, receive, send)
            return

        content_length = self._content_length(scope)
        if content_length is not None and content_length > self.max_bytes:
            await self._reject(scope, receive, send)
            return

        messages: list[Message] = []
        body_size = 0

        while True:
            message = await receive()
            messages.append(message)

            if message["type"] == "http.disconnect":
                break
            if message["type"] != "http.request":
                continue

            body_size += len(message.get("body", b""))
            if body_size > self.max_bytes:
                await self._reject(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        message_index = 0

        async def replay_receive() -> Message:
            nonlocal message_index
            if message_index < len(messages):
                message = messages[message_index]
                message_index += 1
                return message
            return {
                "type": "http.request",
                "body": b"",
                "more_body": False,
            }

        await self.app(scope, replay_receive, send)

    @staticmethod
    def _content_length(scope: Scope) -> int | None:
        for name, value in scope.get("headers", []):
            if name.lower() != b"content-length":
                continue
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                return None
            return parsed if parsed >= 0 else None
        return None

    async def _reject(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        response = JSONResponse(
            status_code=413,
            content={
                "detail": (
                    "Webhook payload exceeds the configured "
                    f"{self.max_bytes}-byte limit"
                )
            },
        )
        await response(scope, receive, send)
