from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from app.ml.events import extract_semantic_events
from app.ml.profiles import update_wallet_profiles
from app.ml.quality import (
    quality_flags_for_transaction_record,
    validate_alert_quality,
    validate_score_quality,
    validate_semantic_event_quality,
)
from app.ml.rules import generate_rule_alerts
from app.ml.scoring import score_semantic_events
from app.ml.token_memory import extract_wallet_token_updates


FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "helius"
    / "jupiter_swap_buy.json"
)


class SystemSmokeTests(unittest.TestCase):
    def test_fixture_runs_through_semantic_intelligence_pipeline(self) -> None:
        payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
        events = extract_semantic_events(payload)
        scores = score_semantic_events(events)
        alerts = generate_rule_alerts(events, scores)
        profiles = update_wallet_profiles(events, scores)
        token_positions = extract_wallet_token_updates(events)

        self.assertTrue(events)
        self.assertEqual(len(events), len(scores))
        self.assertTrue(profiles)
        self.assertTrue(token_positions)

        for event, score in zip(events, scores, strict=True):
            event_flags = validate_semantic_event_quality(event)
            score_flags = validate_score_quality(score)
            record = event.model_dump()
            record.update(
                {
                    "whale_score": score.whale_score,
                    "intent_score": score.intent_score,
                    "risk_score": score.risk_score,
                    "total_score": score.total_score,
                }
            )
            record_flags = quality_flags_for_transaction_record(record)

            self.assertIsInstance(event_flags, list)
            self.assertIsInstance(score_flags, list)
            self.assertIsInstance(record_flags, list)
            for value in (
                score.confidence,
                score.whale_score,
                score.intent_score,
                score.risk_score,
                score.total_score,
            ):
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

        for alert in alerts:
            self.assertIsInstance(
                validate_alert_quality(alert.model_dump()),
                list,
            )

        for profile in profiles:
            self.assertTrue(math.isfinite(profile.profile_score))
            self.assertGreaterEqual(profile.profile_score, 0.0)
            self.assertLessEqual(profile.profile_score, 1.0)

        for position in token_positions:
            self.assertTrue(math.isfinite(position.accumulation_score))
            self.assertTrue(math.isfinite(position.distribution_score))


if __name__ == "__main__":
    unittest.main()
