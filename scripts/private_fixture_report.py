"""Generate an aggregate Markdown report for private Helius fixtures."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.batch_inspect_payloads import (
    DEFAULT_FIXTURE_DIR,
    PayloadInspection,
    analyze_directory,
)


DEFAULT_REPORT_PATH = Path("reports/private_fixture_report.md")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a privacy-conscious aggregate report for local "
            "Helius fixtures."
        )
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_FIXTURE_DIR,
        help=f"Fixture directory. Default: {DEFAULT_FIXTURE_DIR}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Markdown output path. Default: {DEFAULT_REPORT_PATH}",
    )
    return parser.parse_args(argv)


def _counter_table(counter: Counter[str], empty_message: str) -> str:
    if not counter:
        return empty_message

    lines = ["| Value | Count |", "| --- | ---: |"]
    lines.extend(
        f"| `{value}` | {count} |"
        for value, count in sorted(
            counter.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )
    return "\n".join(lines)


def _error_table(results: Sequence[PayloadInspection]) -> str:
    failures = [result for result in results if result.error]
    if not failures:
        return "No parser errors."

    lines = ["| File | Error |", "| --- | --- |"]
    for result in failures:
        safe_error = str(result.error).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| `{result.file}` | {safe_error} |")
    return "\n".join(lines)


def _zero_event_files(results: Sequence[PayloadInspection]) -> str:
    files = [
        result.file
        for result in results
        if result.error is None and result.semantic_event_count == 0
    ]
    if not files:
        return "No successful files produced zero semantic events."
    return "\n".join(f"- `{file}`" for file in files)


def build_report(
    results: Sequence[PayloadInspection],
    source_directory: Path,
) -> str:
    event_types: Counter[str] = Counter()
    intents: Counter[str] = Counter()
    quality_flags: Counter[str] = Counter()

    for result in results:
        event_types.update(result.event_types)
        intents.update(result.intents)
        quality_flags.update(result.quality_flags)

    total_events = sum(result.semantic_event_count for result in results)
    failed_files = sum(result.error is not None for result in results)
    source_label = source_directory.as_posix()

    return "\n".join(
        [
            "# Private Helius Fixture Report",
            "",
            "This report contains aggregate parser results only. Full wallet "
            "addresses are omitted by default.",
            "",
            f"- Source directory: `{source_label}`",
            f"- Total files: {len(results)}",
            f"- Files with parser errors: {failed_files}",
            f"- Total semantic events: {total_events}",
            "",
            "## Top Event Types",
            "",
            _counter_table(event_types, "No semantic event types observed."),
            "",
            "## Top Intents",
            "",
            _counter_table(intents, "No semantic intents observed."),
            "",
            "## Top Quality Flags",
            "",
            _counter_table(quality_flags, "No quality flags observed."),
            "",
            "## Files With Parser Errors",
            "",
            _error_table(results),
            "",
            "## Files With Suspiciously Zero Semantic Events",
            "",
            _zero_event_files(results),
            "",
        ]
    )


def generate_report(directory: Path, output: Path) -> tuple[Path, int]:
    results = analyze_directory(directory)
    report = build_report(results, directory)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    failure_count = sum(result.error is not None for result in results)
    return output, failure_count


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        output, failure_count = generate_report(args.dir, args.output)
    except (FileNotFoundError, NotADirectoryError, OSError) as error:
        print(f"Report generation failed: {error}", file=sys.stderr)
        return 1

    print(f"Wrote private fixture report to {output}")
    if failure_count:
        print(
            f"Report contains {failure_count} file-level parser error(s).",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
