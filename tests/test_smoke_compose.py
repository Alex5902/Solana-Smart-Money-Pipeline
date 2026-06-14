from __future__ import annotations

import argparse
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

from scripts.smoke_compose import INITIAL_CHECKS, run_smoke


class FakeResponse:
    def __init__(self, status: int, payload: Any) -> None:
        self.status = status
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def endpoint_payload(path: str) -> dict[str, Any]:
    payloads = {
        "/health": {
            "status": "healthy",
            "redis": "connected",
            "model": "ready",
            "webhook_secret_configured": True,
        },
        "/radar": {
            "transactions": [],
            "observations": [],
            "alerts": [],
        },
        "/alerts": {"count": 0, "alerts": []},
        "/wallets": {"count": 0, "wallets": []},
        "/accumulation": {"count": 0, "positions": []},
        "/distribution": {"count": 0, "positions": []},
        "/edge": {"count": 0, "wallets": []},
        "/quality": {"count": 0, "transactions": []},
        "/webhook": {"status": "accepted", "model_ready": True},
    }
    return payloads[path]


def args(
    *,
    allow_degraded_health: bool = False,
    fixture: Path | None = None,
    secret: str | None = None,
) -> argparse.Namespace:
    return argparse.Namespace(
        backend="http://localhost:8000",
        allow_degraded_health=allow_degraded_health,
        fixture=fixture,
        secret=secret,
    )


class ComposeSmokeTests(unittest.TestCase):
    def test_all_required_endpoints_pass(self) -> None:
        calls: list[str] = []

        def opener(request: Any, timeout: int) -> FakeResponse:
            del timeout
            calls.append(request.full_url)
            path = request.full_url.removeprefix("http://localhost:8000")
            return FakeResponse(200, endpoint_payload(path))

        output: list[str] = []
        exit_code = run_smoke(args(), opener=opener, emit=output.append)

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(calls), len(INITIAL_CHECKS))
        self.assertTrue(any("PASS GET /quality" in line for line in output))
        self.assertIn(
            "SMOKE PASS: all required deployment checks passed",
            output[-1],
        )

    def test_degraded_health_requires_explicit_allowance(self) -> None:
        def opener(request: Any, timeout: int) -> FakeResponse:
            del timeout
            path = request.full_url.removeprefix("http://localhost:8000")
            if path == "/health":
                body = json.dumps(
                    {
                        "status": "degraded",
                        "redis": "connected",
                        "model": "unavailable",
                        "webhook_secret_configured": True,
                    }
                ).encode("utf-8")
                raise HTTPError(
                    request.full_url,
                    503,
                    "Service Unavailable",
                    {},
                    io.BytesIO(body),
                )
            return FakeResponse(200, endpoint_payload(path))

        denied_output: list[str] = []
        allowed_output: list[str] = []

        denied = run_smoke(args(), opener=opener, emit=denied_output.append)
        allowed = run_smoke(
            args(allow_degraded_health=True),
            opener=opener,
            emit=allowed_output.append,
        )

        self.assertEqual(denied, 1)
        self.assertEqual(allowed, 0)
        self.assertTrue(
            any(
                "PASS GET /health: HTTP 503 status=degraded" in line
                for line in allowed_output
            )
        )

    def test_required_endpoint_failure_returns_nonzero(self) -> None:
        def opener(request: Any, timeout: int) -> FakeResponse:
            del timeout
            path = request.full_url.removeprefix("http://localhost:8000")
            if path == "/wallets":
                return FakeResponse(200, {"count": 0, "wallets": "bad"})
            return FakeResponse(200, endpoint_payload(path))

        output: list[str] = []
        exit_code = run_smoke(args(), opener=opener, emit=output.append)

        self.assertEqual(exit_code, 1)
        self.assertTrue(any("FAIL GET /wallets" in line for line in output))

    def test_fixture_replay_posts_and_rechecks_endpoints(self) -> None:
        requests: list[Any] = []

        def opener(request: Any, timeout: int) -> FakeResponse:
            del timeout
            requests.append(request)
            path = request.full_url.removeprefix("http://localhost:8000")
            return FakeResponse(200, endpoint_payload(path))

        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = Path(temp_dir) / "fixture.json"
            fixture.write_text(
                json.dumps([{"signature": "fixture-signature"}]),
                encoding="utf-8",
            )
            exit_code = run_smoke(
                args(fixture=fixture, secret="test-secret"),
                opener=opener,
                emit=lambda _: None,
            )

        webhook_requests = [
            request
            for request in requests
            if request.full_url.endswith("/webhook")
        ]
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(webhook_requests), 1)
        self.assertEqual(webhook_requests[0].method, "POST")
        self.assertEqual(
            webhook_requests[0].get_header("Authorization"),
            "test-secret",
        )
        self.assertEqual(len(requests), 14)

    def test_fixture_and_secret_must_be_provided_together(self) -> None:
        output: list[str] = []
        exit_code = run_smoke(
            args(fixture=Path("fixture.json")),
            opener=lambda *_args, **_kwargs: None,
            emit=output.append,
        )

        self.assertEqual(exit_code, 2)
        self.assertIn(
            "--fixture and --secret must be provided together",
            output[-1],
        )


if __name__ == "__main__":
    unittest.main()
