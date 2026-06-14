"""Replay a local Helius-style JSON payload into the FastAPI webhook."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="POST a local Helius payload to the backend /webhook."
    )
    parser.add_argument(
        "--file",
        required=True,
        type=Path,
        help="Path to a Helius enhanced webhook JSON list payload.",
    )
    parser.add_argument(
        "--backend",
        default="http://localhost:8000",
        help="Backend base URL. Default: http://localhost:8000",
    )
    parser.add_argument(
        "--secret",
        help=(
            "Webhook secret. Defaults to the HELIUS_WEBHOOK_SECRET "
            "environment variable."
        ),
    )
    return parser.parse_args()


def load_payload(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def response_text(body: bytes) -> str:
    text = body.decode("utf-8", errors="replace")
    try:
        return json.dumps(json.loads(text), indent=2, sort_keys=True)
    except json.JSONDecodeError:
        return text


def main() -> int:
    args = parse_args()
    secret = args.secret or os.environ.get("HELIUS_WEBHOOK_SECRET")
    if not secret:
        print(
            "Webhook secret is required. Pass --secret or set "
            "HELIUS_WEBHOOK_SECRET.",
            file=sys.stderr,
        )
        return 2

    try:
        payload = load_payload(args.file)
    except FileNotFoundError:
        print(f"Payload file not found: {args.file}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as error:
        print(
            f"Payload file contains invalid JSON: {error}",
            file=sys.stderr,
        )
        return 1
    except OSError as error:
        print(f"Could not read payload file: {error}", file=sys.stderr)
        return 1

    endpoint = f"{args.backend.rstrip('/')}/webhook"
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Accept": "application/json",
            "Authorization": secret,
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            body = response.read()
    except HTTPError as error:
        body = error.read()
        print(
            f"Webhook returned HTTP {error.code} {error.reason}:\n"
            f"{response_text(body)}",
            file=sys.stderr,
        )
        return 1
    except URLError as error:
        print(
            f"Could not reach backend at {endpoint}: {error.reason}",
            file=sys.stderr,
        )
        return 1
    except TimeoutError:
        print(
            f"Timed out while contacting backend at {endpoint}.",
            file=sys.stderr,
        )
        return 1

    print(response_text(body))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
