"""Inspect a Helius-style payload through the local intelligence pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ml.events import extract_semantic_events
from app.ml.features import extract_wallet_transactions
from app.ml.rules import generate_rule_alerts
from app.ml.scoring import score_semantic_events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect wallet transactions, semantic events, scores, and "
            "rule alerts without Redis or FastAPI."
        )
    )
    parser.add_argument(
        "--file",
        required=True,
        type=Path,
        help="Path to a Helius enhanced webhook JSON list payload.",
    )
    return parser.parse_args()


def load_payload(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def print_records(title: str, records: list[Any]) -> None:
    serialized = [
        (
            record.model_dump(mode="json")
            if hasattr(record, "model_dump")
            else record
        )
        for record in records
    ]
    print(f"\n{title} ({len(serialized)})")
    print(json.dumps(serialized, indent=2, sort_keys=True))


def main() -> int:
    args = parse_args()
    try:
        payload = load_payload(args.file)
        wallet_transactions = extract_wallet_transactions(payload)
        semantic_events = extract_semantic_events(payload)
        scores = score_semantic_events(semantic_events)
        alerts = generate_rule_alerts(semantic_events, scores)
    except FileNotFoundError:
        print(f"Payload file not found: {args.file}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as error:
        print(
            f"Payload file contains invalid JSON: {error}",
            file=sys.stderr,
        )
        return 1
    except (OSError, TypeError, ValueError) as error:
        print(f"Payload inspection failed: {error}", file=sys.stderr)
        return 1

    print(f"Payload: {args.file.resolve()}")
    print_records("Wallet transactions", wallet_transactions)
    print_records("Semantic events", semantic_events)
    print_records("Event scores", scores)
    print_records("Rule alerts", alerts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
