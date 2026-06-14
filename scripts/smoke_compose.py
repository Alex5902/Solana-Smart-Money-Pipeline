"""Deterministic HTTP smoke test for the Docker Compose deployment."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_BACKEND = "http://localhost:8000"
REQUEST_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class EndpointCheck:
    path: str
    list_field: str | None = None
    required_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class HttpResult:
    status: int | None
    payload: Any
    error: str | None = None


INITIAL_CHECKS = (
    EndpointCheck(
        "/health",
        required_fields=(
            "status",
            "redis",
            "model",
            "webhook_secret_configured",
        ),
    ),
    EndpointCheck(
        "/radar",
        required_fields=("transactions", "observations", "alerts"),
    ),
    EndpointCheck("/alerts", list_field="alerts"),
    EndpointCheck("/wallets", list_field="wallets"),
    EndpointCheck("/accumulation", list_field="positions"),
    EndpointCheck("/distribution", list_field="positions"),
    EndpointCheck("/edge", list_field="wallets"),
    EndpointCheck("/quality", list_field="transactions"),
)

POST_REPLAY_CHECKS = (
    EndpointCheck(
        "/radar",
        required_fields=("transactions", "observations", "alerts"),
    ),
    EndpointCheck("/alerts", list_field="alerts"),
    EndpointCheck("/wallets", list_field="wallets"),
    EndpointCheck("/accumulation", list_field="positions"),
    EndpointCheck("/quality", list_field="transactions"),
)

Opener = Callable[..., Any]
Emitter = Callable[[str], None]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the Solana intelligence API endpoints and optionally "
            "replay a local Helius fixture."
        )
    )
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help=f"Backend base URL. Default: {DEFAULT_BACKEND}",
    )
    parser.add_argument(
        "--allow-degraded-health",
        action="store_true",
        help="Accept a structured degraded response from GET /health.",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        help="Optional Helius fixture to POST to /webhook.",
    )
    parser.add_argument(
        "--secret",
        help="Webhook authorization secret used with --fixture.",
    )
    return parser.parse_args(argv)


def _decode_json(body: bytes) -> tuple[Any, str | None]:
    try:
        return json.loads(body.decode("utf-8")), None
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        return None, f"response was not valid JSON: {error}"


def request_json(
    backend: str,
    path: str,
    *,
    method: str = "GET",
    payload: Any = None,
    secret: str | None = None,
    opener: Opener | None = None,
) -> HttpResult:
    endpoint = f"{backend.rstrip('/')}{path}"
    headers = {"Accept": "application/json"}
    body: bytes | None = None

    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if secret:
        headers["Authorization"] = secret

    request = Request(
        endpoint,
        data=body,
        headers=headers,
        method=method,
    )
    open_url = opener or urlopen

    try:
        with open_url(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            response_body = response.read()
            status = int(response.status)
    except HTTPError as error:
        response_body = error.read()
        status = int(error.code)
    except URLError as error:
        return HttpResult(
            status=None,
            payload=None,
            error=f"connection failed: {error.reason}",
        )
    except TimeoutError:
        return HttpResult(
            status=None,
            payload=None,
            error="request timed out",
        )
    except OSError as error:
        return HttpResult(
            status=None,
            payload=None,
            error=f"request failed: {error}",
        )

    decoded, decode_error = _decode_json(response_body)
    return HttpResult(
        status=status,
        payload=decoded,
        error=decode_error,
    )


def _validate_endpoint(
    check: EndpointCheck,
    result: HttpResult,
    *,
    allow_degraded_health: bool,
) -> str | None:
    if result.error:
        return result.error
    if result.status is None:
        return "missing HTTP status"
    if not isinstance(result.payload, dict):
        return "response JSON must be an object"

    if check.path == "/health":
        health_status = str(result.payload.get("status") or "").lower()
        if health_status == "degraded" and allow_degraded_health:
            if result.status not in {200, 503}:
                return f"degraded health returned HTTP {result.status}"
        elif result.status < 200 or result.status >= 300:
            return f"returned HTTP {result.status}"
        elif health_status != "healthy":
            return (
                "health status must be healthy"
                " unless --allow-degraded-health is used"
            )
    elif result.status < 200 or result.status >= 300:
        return f"returned HTTP {result.status}"

    missing_fields = [
        field
        for field in check.required_fields
        if field not in result.payload
    ]
    if missing_fields:
        return f"missing fields: {', '.join(missing_fields)}"

    if check.list_field is not None:
        list_value = result.payload.get(check.list_field)
        if not isinstance(list_value, list):
            return f"field {check.list_field!r} must be a list"

    return None


def run_checks(
    backend: str,
    checks: Sequence[EndpointCheck],
    *,
    allow_degraded_health: bool,
    opener: Opener | None = None,
    emit: Emitter = print,
    phase: str | None = None,
) -> bool:
    if phase:
        emit(f"\n{phase}")

    passed = True
    for check in checks:
        result = request_json(
            backend,
            check.path,
            opener=opener,
        )
        failure = _validate_endpoint(
            check,
            result,
            allow_degraded_health=allow_degraded_health,
        )
        if failure:
            passed = False
            emit(f"FAIL GET {check.path}: {failure}")
            continue

        detail = f"HTTP {result.status}"
        if check.path == "/health":
            detail += f" status={result.payload['status']}"
        elif check.list_field:
            detail += (
                f" {check.list_field}="
                f"{len(result.payload[check.list_field])}"
            )
        emit(f"PASS GET {check.path}: {detail}")

    return passed


def load_fixture(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or not payload:
        raise ValueError("fixture must contain a non-empty JSON list")
    return payload


def replay_fixture(
    backend: str,
    fixture: Path,
    secret: str,
    *,
    opener: Opener | None = None,
    emit: Emitter = print,
) -> bool:
    try:
        payload = load_fixture(fixture)
    except FileNotFoundError:
        emit(f"FAIL POST /webhook: fixture not found: {fixture}")
        return False
    except json.JSONDecodeError as error:
        emit(f"FAIL POST /webhook: fixture contains invalid JSON: {error}")
        return False
    except (OSError, ValueError) as error:
        emit(f"FAIL POST /webhook: could not load fixture: {error}")
        return False

    result = request_json(
        backend,
        "/webhook",
        method="POST",
        payload=payload,
        secret=secret,
        opener=opener,
    )
    if result.error:
        emit(f"FAIL POST /webhook: {result.error}")
        return False
    if result.status is None or not 200 <= result.status < 300:
        emit(f"FAIL POST /webhook: returned HTTP {result.status}")
        return False
    if not isinstance(result.payload, dict):
        emit("FAIL POST /webhook: response JSON must be an object")
        return False
    if result.payload.get("status") != "accepted":
        emit("FAIL POST /webhook: response status was not accepted")
        return False

    emit(
        "PASS POST /webhook: "
        f"HTTP {result.status} fixture={fixture}"
    )
    return True


def run_smoke(
    args: argparse.Namespace,
    *,
    opener: Opener | None = None,
    emit: Emitter = print,
) -> int:
    backend = str(args.backend).strip().rstrip("/")
    if not backend:
        emit("FAIL configuration: --backend cannot be empty")
        return 2
    if bool(args.fixture) != bool(args.secret):
        emit(
            "FAIL configuration: --fixture and --secret must be provided together"
        )
        return 2

    emit(f"Compose smoke target: {backend}")
    passed = run_checks(
        backend,
        INITIAL_CHECKS,
        allow_degraded_health=args.allow_degraded_health,
        opener=opener,
        emit=emit,
        phase="Initial endpoint checks",
    )

    if args.fixture and args.secret:
        emit("\nFixture replay")
        replay_passed = replay_fixture(
            backend,
            args.fixture,
            args.secret,
            opener=opener,
            emit=emit,
        )
        passed = replay_passed and passed

        if replay_passed:
            passed = (
                run_checks(
                    backend,
                    POST_REPLAY_CHECKS,
                    allow_degraded_health=args.allow_degraded_health,
                    opener=opener,
                    emit=emit,
                    phase="Post-replay endpoint checks",
                )
                and passed
            )

    if passed:
        emit("\nSMOKE PASS: all required deployment checks passed")
        return 0

    emit("\nSMOKE FAIL: one or more required deployment checks failed")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    return run_smoke(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
