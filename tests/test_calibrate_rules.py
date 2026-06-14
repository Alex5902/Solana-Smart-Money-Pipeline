from __future__ import annotations

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from app.ml.rules import RuleThresholds, generate_rule_alerts
from scripts.calibrate_rules import (
    load_calibration_input,
    parse_threshold_grid,
    run_calibration,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "helius"


class RuleCalibrationTests(unittest.TestCase):
    def test_calibration_writes_csv_and_thresholds_change_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "fixtures"
            root.mkdir()
            shutil.copy(
                FIXTURE_DIR / "jupiter_swap_buy.json",
                root / "buy.json",
            )
            output = Path(temp_dir) / "reports" / "calibration.csv"
            console: list[str] = []

            exit_code = run_calibration(
                root,
                output,
                total_score_thresholds=(0.5, 0.9),
                risk_score_thresholds=(0.9,),
                whale_score_thresholds=(0.9,),
                emit=console.append,
            )
            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(rows), 2)
        self.assertGreater(
            int(rows[0]["total_alerts"]),
            int(rows[1]["total_alerts"]),
        )
        self.assertEqual(rows[0]["total_events"], "2")
        self.assertTrue(any("threshold_sets=2" in line for line in console))

    def test_custom_rule_thresholds_do_not_change_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            shutil.copy(
                FIXTURE_DIR / "jupiter_swap_buy.json",
                root / "buy.json",
            )
            calibration_input = load_calibration_input(root)

        default_alerts = generate_rule_alerts(
            calibration_input.events,
            calibration_input.scores,
        )
        strict_alerts = generate_rule_alerts(
            calibration_input.events,
            calibration_input.scores,
            thresholds=RuleThresholds(
                total_score_threshold=0.9,
                risk_score_threshold=0.9,
                whale_score_threshold=0.9,
            ),
        )
        repeated_default_alerts = generate_rule_alerts(
            calibration_input.events,
            calibration_input.scores,
        )

        self.assertGreater(len(default_alerts), len(strict_alerts))
        self.assertEqual(
            [alert.alert_type for alert in default_alerts],
            [alert.alert_type for alert in repeated_default_alerts],
        )

    def test_calibration_writes_csv_but_fails_on_bad_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "fixtures"
            root.mkdir()
            (root / "bad.json").write_text("{", encoding="utf-8")
            output = Path(temp_dir) / "reports" / "calibration.csv"
            errors: list[str] = []

            exit_code = run_calibration(
                root,
                output,
                total_score_thresholds=(0.7,),
                risk_score_thresholds=(0.7,),
                whale_score_thresholds=(0.75,),
                emit=lambda _: None,
                emit_error=errors.append,
            )
            output_exists = output.exists()

        self.assertEqual(exit_code, 1)
        self.assertTrue(output_exists)
        self.assertTrue(any("bad.json" in line for line in errors))

    def test_threshold_grid_parsing_deduplicates_values(self) -> None:
        self.assertEqual(
            parse_threshold_grid("0.5, 0.7,0.5"),
            (0.5, 0.7),
        )


if __name__ == "__main__":
    unittest.main()
