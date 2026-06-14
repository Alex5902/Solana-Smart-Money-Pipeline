from __future__ import annotations

import unittest

from app.ml.quality import (
    quality_flags_for_transaction_record,
    validate_alert_quality,
    validate_score_quality,
    validate_semantic_event_quality,
)


WALLET = "11111111111111111111111111111111"


class QualityGuardrailTests(unittest.TestCase):
    def test_confidence_above_one_is_flagged(self) -> None:
        flags = validate_semantic_event_quality(
            {
                "wallet": WALLET,
                "timestamp": 1_700_000_000,
                "event_type": "balance_change",
                "intent": "unknown",
                "confidence": 1.2,
                "sol_delta": 0.0,
                "token_in": [],
                "token_out": [],
                "destination_category": "unknown",
                "program_categories": [],
                "labels": [],
            }
        )

        self.assertIn("confidence_outside_0_1", flags)

    def test_negative_score_is_flagged(self) -> None:
        flags = validate_score_quality(
            {
                "wallet": WALLET,
                "timestamp": 1_700_000_000,
                "total_score": -0.1,
            }
        )

        self.assertIn("total_score_outside_0_1", flags)

    def test_probable_buy_without_evidence_is_flagged(self) -> None:
        flags = validate_semantic_event_quality(
            {
                "wallet": WALLET,
                "timestamp": 1_700_000_000,
                "event_type": "dex_swap",
                "intent": "probable_buy",
                "confidence": 0.85,
                "sol_delta": 0.0,
                "token_in": [],
                "token_out": [],
                "destination_category": "unknown",
                "program_categories": [],
                "labels": [],
            }
        )

        self.assertIn(
            "probable_buy_missing_inflow_or_spend_evidence",
            flags,
        )

    def test_high_alert_without_reasons_is_flagged(self) -> None:
        flags = validate_alert_quality(
            {
                "wallet": WALLET,
                "timestamp": 1_700_000_000,
                "severity": "high",
                "confidence": 0.9,
                "score": 0.9,
                "reasons": [],
            }
        )

        self.assertIn("high_severity_alert_missing_reasons", flags)

    def test_missing_identity_and_impossible_token_amount_are_flagged(self) -> None:
        flags = validate_semantic_event_quality(
            {
                "wallet": "",
                "timestamp": None,
                "event_type": "token_transfer",
                "intent": "transfer",
                "confidence": 0.65,
                "sol_delta": 0.0,
                "token_in": [
                    {
                        "mint": "mint",
                        "amount": -10,
                    }
                ],
                "token_out": [],
            }
        )

        self.assertIn("missing_wallet", flags)
        self.assertIn("missing_or_invalid_timestamp", flags)
        self.assertIn("token_in_amount_invalid", flags)

    def test_probable_sell_without_evidence_is_flagged(self) -> None:
        flags = validate_semantic_event_quality(
            {
                "wallet": WALLET,
                "timestamp": 1_700_000_000,
                "event_type": "dex_swap",
                "intent": "probable_sell",
                "confidence": 0.85,
                "sol_delta": 0.0,
                "token_in": [],
                "token_out": [],
                "destination_category": "unknown",
                "program_categories": [],
                "labels": [],
            }
        )

        self.assertIn(
            "probable_sell_missing_outflow_or_receive_evidence",
            flags,
        )

    def test_routing_label_with_unknown_destination_is_flagged(self) -> None:
        flags = validate_semantic_event_quality(
            {
                "wallet": WALLET,
                "timestamp": 1_700_000_000,
                "event_type": "dex_swap",
                "intent": "unknown",
                "confidence": 0.5,
                "sol_delta": 0.0,
                "token_in": [],
                "token_out": [],
                "destination_category": "unknown",
                "program_categories": ["dex_aggregator"],
                "labels": ["Jupiter Aggregator v6"],
            }
        )

        self.assertIn("routing_label_with_unknown_destination", flags)

    def test_edge_score_without_priced_events_is_flagged(self) -> None:
        flags = quality_flags_for_transaction_record(
            {
                "wallet": WALLET,
                "timestamp": 1_700_000_000,
                "edge_score": 0.8,
                "events_with_price": 0,
            }
        )

        self.assertIn("edge_score_without_priced_events", flags)


if __name__ == "__main__":
    unittest.main()
