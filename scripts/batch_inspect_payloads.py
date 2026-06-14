"""Batch-inspect private Helius payloads without network access."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ml.events import extract_semantic_events
from app.ml.features import extract_wallet_transactions
from app.ml.quality import (
    quality_flags_for_transaction_record,
    validate_alert_quality,
    validate_score_quality,
    validate_semantic_event_quality,
)
from app.ml.rules import generate_rule_alerts
from app.ml.scoring import score_semantic_events


DEFAULT_FIXTURE_DIR = Path("private_fixtures/helius")
SUMMARY_COLUMNS = (
    "file",
    "transaction_count",
    "semantic_event_count",
    "alert_count",
    "quality_flag_count",
    "probable_buy_count",
    "probable_sell_count",
    "unknown_count",
)


@dataclass
class PayloadInspection:
    file: str
    transaction_count: int = 0
    semantic_event_count: int = 0
    alert_count: int = 0
    quality_flag_count: int = 0
    probable_buy_count: int = 0
    probable_sell_count: int = 0
    unknown_count: int = 0
    event_types: Counter[str] = field(default_factory=Counter)
    intents: Counter[str] = field(default_factory=Counter)
    quality_flags: Counter[str] = field(default_factory=Counter)
    error: str | None = None

    def summary_row(self) -> dict[str, str]:
        return {
            "file": self.file,
            "transaction_count": str(self.transaction_count),
            "semantic_event_count": str(self.semantic_event_count),
            "alert_count": str(self.alert_count),
            "quality_flag_count": str(self.quality_flag_count),
            "probable_buy_count": str(self.probable_buy_count),
            "probable_sell_count": str(self.probable_sell_count),
            "unknown_count": str(self.unknown_count),
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recursively inspect local Helius JSON payloads through the "
            "deterministic intelligence pipeline."
        )
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_FIXTURE_DIR,
        help=f"Fixture directory. Default: {DEFAULT_FIXTURE_DIR}",
    )
    return parser.parse_args(argv)


def _load_payload(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _record_quality_flags(event: Any, score: Any) -> list[str]:
    record = event.model_dump()
    record.update(
        {
            "whale_score": score.whale_score,
            "intent_score": score.intent_score,
            "risk_score": score.risk_score,
            "total_score": score.total_score,
            "score_reasons": score.reasons,
        }
    )
    return list(
        dict.fromkeys(
            [
                *validate_semantic_event_quality(event),
                *validate_score_quality(score),
                *quality_flags_for_transaction_record(record),
            ]
        )
    )


def inspect_payload_file(path: Path, root: Path) -> PayloadInspection:
    relative_name = path.relative_to(root).as_posix()
    result = PayloadInspection(file=relative_name)

    try:
        payload = _load_payload(path)
        wallet_transactions = extract_wallet_transactions(payload)
        semantic_events = extract_semantic_events(payload)
        scores = score_semantic_events(semantic_events)
        alerts = generate_rule_alerts(semantic_events, scores)
    except (
        OSError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ) as error:
        result.error = f"{type(error).__name__}: {error}"
        return result

    result.transaction_count = len(wallet_transactions)
    result.semantic_event_count = len(semantic_events)
    result.alert_count = len(alerts)
    result.event_types.update(event.event_type for event in semantic_events)
    result.intents.update(event.intent for event in semantic_events)
    result.probable_buy_count = result.intents["probable_buy"]
    result.probable_sell_count = result.intents["probable_sell"]
    result.unknown_count = result.intents["unknown"]

    for event, score in zip(semantic_events, scores, strict=True):
        result.quality_flags.update(_record_quality_flags(event, score))
    for alert in alerts:
        result.quality_flags.update(
            validate_alert_quality(alert.model_dump())
        )

    result.quality_flag_count = sum(result.quality_flags.values())
    return result


def analyze_directory(directory: Path) -> list[PayloadInspection]:
    root = directory.resolve()
    if not root.exists():
        raise FileNotFoundError(f"fixture directory not found: {directory}")
    if not root.is_dir():
        raise NotADirectoryError(f"fixture path is not a directory: {directory}")

    files = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".json"
        ),
        key=lambda path: path.relative_to(root).as_posix().lower(),
    )
    return [inspect_payload_file(path, root) for path in files]


def format_summary_table(results: Sequence[PayloadInspection]) -> str:
    rows = [result.summary_row() for result in results]
    widths = {
        column: max(
            len(column),
            *(len(row[column]) for row in rows),
        )
        if rows
        else len(column)
        for column in SUMMARY_COLUMNS
    }

    def format_row(row: dict[str, str]) -> str:
        return " | ".join(
            row[column].ljust(widths[column])
            for column in SUMMARY_COLUMNS
        )

    header = format_row({column: column for column in SUMMARY_COLUMNS})
    separator = "-+-".join("-" * widths[column] for column in SUMMARY_COLUMNS)
    return "\n".join([header, separator, *(format_row(row) for row in rows)])


def run_batch(directory: Path, emit: Any = print) -> int:
    try:
        results = analyze_directory(directory)
    except (FileNotFoundError, NotADirectoryError, OSError) as error:
        emit(f"ERROR: {error}")
        return 1

    emit(format_summary_table(results))

    failures = [result for result in results if result.error]
    if failures:
        emit("\nFile errors:")
        for result in failures:
            emit(f"- {result.file}: {result.error}")

    emit(
        "\nSummary: "
        f"files={len(results)} "
        f"failed={len(failures)} "
        f"semantic_events="
        f"{sum(result.semantic_event_count for result in results)}"
    )
    return 1 if failures else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_batch(args.dir)


if __name__ == "__main__":
    raise SystemExit(main())
