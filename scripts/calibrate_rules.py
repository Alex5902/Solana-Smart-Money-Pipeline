"""Calibrate deterministic rule thresholds against local Helius fixtures."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ml.events import SemanticTransactionEvent, extract_semantic_events
from app.ml.rules import RuleThresholds, generate_rule_alerts
from app.ml.scoring import EventScore, score_semantic_events
from scripts.batch_inspect_payloads import DEFAULT_FIXTURE_DIR


DEFAULT_THRESHOLD_GRID = "0.5,0.6,0.7,0.8,0.9"
DEFAULT_OUTPUT_PATH = Path("reports/rule_calibration.csv")
ALERT_TYPES = (
    "probable_accumulation",
    "probable_distribution",
    "cex_deposit_risk",
    "large_wallet_activity",
    "dex_swap_high_intent",
)
CALIBRATION_COLUMNS = (
    "threshold_set",
    "total_events",
    "total_alerts",
    "alerts_per_100_events",
    "accumulation_alerts",
    "distribution_alerts",
    "cex_risk_alerts",
    "large_activity_alerts",
    "dex_swap_high_intent_alerts",
)


@dataclass(frozen=True)
class CalibrationRow:
    threshold_set: str
    total_events: int
    total_alerts: int
    alerts_per_100_events: float
    accumulation_alerts: int
    distribution_alerts: int
    cex_risk_alerts: int
    large_activity_alerts: int
    dex_swap_high_intent_alerts: int


@dataclass(frozen=True)
class CalibrationInput:
    events: list[SemanticTransactionEvent]
    scores: list[EventScore]
    files_scanned: int
    errors: tuple[tuple[str, str], ...]


Emitter = Callable[[str], None]


def parse_threshold_grid(value: str) -> tuple[float, ...]:
    parsed: list[float] = []
    for item in value.split(","):
        normalized = item.strip()
        if not normalized:
            continue
        try:
            threshold = float(normalized)
        except ValueError as error:
            raise argparse.ArgumentTypeError(
                f"invalid threshold value: {normalized!r}"
            ) from error
        if not 0.0 <= threshold <= 1.0:
            raise argparse.ArgumentTypeError(
                f"threshold must be between 0.0 and 1.0: {threshold}"
            )
        if threshold not in parsed:
            parsed.append(threshold)

    if not parsed:
        raise argparse.ArgumentTypeError(
            "threshold grid must contain at least one value"
        )
    return tuple(parsed)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_grid = parse_threshold_grid(DEFAULT_THRESHOLD_GRID)
    parser = argparse.ArgumentParser(
        description=(
            "Simulate deterministic rule alert volume across threshold "
            "combinations using local JSON fixtures."
        )
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_FIXTURE_DIR,
        help=f"Fixture directory. Default: {DEFAULT_FIXTURE_DIR}",
    )
    parser.add_argument(
        "--total-score-thresholds",
        type=parse_threshold_grid,
        default=default_grid,
        help=f"Comma-separated grid. Default: {DEFAULT_THRESHOLD_GRID}",
    )
    parser.add_argument(
        "--risk-score-thresholds",
        type=parse_threshold_grid,
        default=default_grid,
        help=f"Comma-separated grid. Default: {DEFAULT_THRESHOLD_GRID}",
    )
    parser.add_argument(
        "--whale-score-thresholds",
        type=parse_threshold_grid,
        default=default_grid,
        help=f"Comma-separated grid. Default: {DEFAULT_THRESHOLD_GRID}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"CSV output path. Default: {DEFAULT_OUTPUT_PATH}",
    )
    return parser.parse_args(argv)


def _fixture_files(directory: Path) -> list[Path]:
    root = directory.resolve()
    if not root.exists():
        raise FileNotFoundError(f"fixture directory not found: {directory}")
    if not root.is_dir():
        raise NotADirectoryError(f"fixture path is not a directory: {directory}")
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".json"
        ),
        key=lambda path: path.relative_to(root).as_posix().lower(),
    )


def load_calibration_input(directory: Path) -> CalibrationInput:
    root = directory.resolve()
    events: list[SemanticTransactionEvent] = []
    scores: list[EventScore] = []
    errors: list[tuple[str, str]] = []
    files = _fixture_files(root)

    for path in files:
        relative_name = path.relative_to(root).as_posix()
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload: Any = json.load(handle)
            file_events = extract_semantic_events(payload)
            file_scores = score_semantic_events(file_events)
        except (
            OSError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
        ) as error:
            errors.append(
                (relative_name, f"{type(error).__name__}: {error}")
            )
            continue

        events.extend(file_events)
        scores.extend(file_scores)

    return CalibrationInput(
        events=events,
        scores=scores,
        files_scanned=len(files),
        errors=tuple(errors),
    )


def _threshold_label(total: float, risk: float, whale: float) -> str:
    return (
        f"total={total:g};"
        f"risk={risk:g};"
        f"whale={whale:g}"
    )


def calibrate_thresholds(
    events: list[SemanticTransactionEvent],
    scores: list[EventScore],
    *,
    total_score_thresholds: Sequence[float],
    risk_score_thresholds: Sequence[float],
    whale_score_thresholds: Sequence[float],
) -> list[CalibrationRow]:
    if len(events) != len(scores):
        raise ValueError("Semantic events and scores must have equal lengths")

    rows: list[CalibrationRow] = []
    total_events = len(events)

    for total_threshold, risk_threshold, whale_threshold in itertools.product(
        total_score_thresholds,
        risk_score_thresholds,
        whale_score_thresholds,
    ):
        thresholds = RuleThresholds(
            total_score_threshold=total_threshold,
            risk_score_threshold=risk_threshold,
            whale_score_threshold=whale_threshold,
        )
        alerts = generate_rule_alerts(
            events,
            scores,
            thresholds=thresholds,
        )
        counts = Counter(alert.alert_type for alert in alerts)
        total_alerts = sum(counts[alert_type] for alert_type in ALERT_TYPES)
        alerts_per_100 = (
            total_alerts / total_events * 100.0
            if total_events
            else 0.0
        )

        rows.append(
            CalibrationRow(
                threshold_set=_threshold_label(
                    total_threshold,
                    risk_threshold,
                    whale_threshold,
                ),
                total_events=total_events,
                total_alerts=total_alerts,
                alerts_per_100_events=round(alerts_per_100, 4),
                accumulation_alerts=counts["probable_accumulation"],
                distribution_alerts=counts["probable_distribution"],
                cex_risk_alerts=counts["cex_deposit_risk"],
                large_activity_alerts=counts["large_wallet_activity"],
                dex_swap_high_intent_alerts=counts[
                    "dex_swap_high_intent"
                ],
            )
        )

    return rows


def write_calibration_csv(
    rows: Sequence[CalibrationRow],
    output: Path,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CALIBRATION_COLUMNS)
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    return output


def format_calibration_table(rows: Sequence[CalibrationRow]) -> str:
    serialized = [
        {
            key: (
                f"{value:.4f}"
                if key == "alerts_per_100_events"
                else str(value)
            )
            for key, value in asdict(row).items()
        }
        for row in rows
    ]
    widths = {
        column: max(
            len(column),
            *(len(row[column]) for row in serialized),
        )
        if serialized
        else len(column)
        for column in CALIBRATION_COLUMNS
    }

    def format_row(row: dict[str, str]) -> str:
        return " | ".join(
            row[column].ljust(widths[column])
            for column in CALIBRATION_COLUMNS
        )

    header = format_row(
        {column: column for column in CALIBRATION_COLUMNS}
    )
    separator = "-+-".join(
        "-" * widths[column]
        for column in CALIBRATION_COLUMNS
    )
    return "\n".join(
        [
            header,
            separator,
            *(format_row(row) for row in serialized),
        ]
    )


def run_calibration(
    directory: Path,
    output: Path,
    *,
    total_score_thresholds: Sequence[float],
    risk_score_thresholds: Sequence[float],
    whale_score_thresholds: Sequence[float],
    emit: Emitter = print,
    emit_error: Emitter | None = None,
) -> int:
    error_output = emit_error or emit
    try:
        calibration_input = load_calibration_input(directory)
    except (FileNotFoundError, NotADirectoryError, OSError) as error:
        error_output(f"Calibration failed: {error}")
        return 1

    rows = calibrate_thresholds(
        calibration_input.events,
        calibration_input.scores,
        total_score_thresholds=total_score_thresholds,
        risk_score_thresholds=risk_score_thresholds,
        whale_score_thresholds=whale_score_thresholds,
    )
    write_calibration_csv(rows, output)

    emit(format_calibration_table(rows))
    emit(
        "\nCalibration summary: "
        f"files={calibration_input.files_scanned} "
        f"failed={len(calibration_input.errors)} "
        f"events={len(calibration_input.events)} "
        f"threshold_sets={len(rows)}"
    )
    emit(f"CSV: {output}")

    if calibration_input.errors:
        error_output("\nFile errors:")
        for file_name, error in calibration_input.errors:
            error_output(f"- {file_name}: {error}")
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return run_calibration(
        args.dir,
        args.output,
        total_score_thresholds=args.total_score_thresholds,
        risk_score_thresholds=args.risk_score_thresholds,
        whale_score_thresholds=args.whale_score_thresholds,
        emit_error=lambda message: print(message, file=sys.stderr),
    )


if __name__ == "__main__":
    raise SystemExit(main())
