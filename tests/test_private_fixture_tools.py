from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.batch_inspect_payloads import analyze_directory, run_batch
from scripts.private_fixture_report import generate_report


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "helius"
WALLET_A = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"


class PrivateFixtureToolTests(unittest.TestCase):
    def test_batch_analysis_recurses_and_reports_file_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            nested = root / "nested"
            nested.mkdir()
            shutil.copy(
                FIXTURE_DIR / "jupiter_swap_buy.json",
                nested / "buy.json",
            )
            (root / "broken.json").write_text("{", encoding="utf-8")

            results = analyze_directory(root)
            output: list[str] = []
            exit_code = run_batch(root, emit=output.append)

        self.assertEqual([result.file for result in results], [
            "broken.json",
            "nested/buy.json",
        ])
        broken, valid = results
        self.assertIsNotNone(broken.error)
        self.assertIsNone(valid.error)
        self.assertGreater(valid.transaction_count, 0)
        self.assertGreater(valid.semantic_event_count, 0)
        self.assertGreater(valid.probable_buy_count, 0)
        self.assertEqual(exit_code, 1)
        self.assertTrue(any("File errors:" in line for line in output))

    def test_batch_analysis_accepts_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output: list[str] = []
            exit_code = run_batch(Path(temp_dir), emit=output.append)

        self.assertEqual(exit_code, 0)
        self.assertTrue(any("files=0" in line for line in output))

    def test_report_aggregates_without_full_wallet_addresses(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "private"
            root.mkdir()
            shutil.copy(
                FIXTURE_DIR / "jupiter_swap_buy.json",
                root / "buy.json",
            )
            (root / "zero.json").write_text(
                json.dumps(
                    [
                        {
                            "signature": "zero-event-signature",
                            "timestamp": 1_700_000_000,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            output = Path(temp_dir) / "reports" / "report.md"

            report_path, failure_count = generate_report(root, output)
            report = report_path.read_text(encoding="utf-8")

        self.assertEqual(failure_count, 0)
        self.assertIn("- Total files: 2", report)
        self.assertIn("## Top Event Types", report)
        self.assertIn("## Top Intents", report)
        self.assertIn("## Top Quality Flags", report)
        self.assertIn("`zero.json`", report)
        self.assertNotIn(WALLET_A, report)

    def test_report_is_written_even_when_a_file_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "private"
            root.mkdir()
            (root / "broken.json").write_text("not json", encoding="utf-8")
            output = Path(temp_dir) / "reports" / "report.md"

            report_path, failure_count = generate_report(root, output)
            report = report_path.read_text(encoding="utf-8")
            report_was_written = report_path.exists()

        self.assertEqual(failure_count, 1)
        self.assertTrue(report_was_written)
        self.assertIn("`broken.json`", report)
        self.assertIn("JSONDecodeError", report)


if __name__ == "__main__":
    unittest.main()
