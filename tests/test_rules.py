import unittest

from app.ml.events import SemanticTransactionEvent
from app.ml.rules import generate_rule_alerts
from app.ml.scoring import EventScore


WALLET_A = "11111111111111111111111111111111"


def build_event(
    *,
    signature: str = "rule-signature",
    event_type: str = "dex_swap",
    intent: str = "probable_buy",
    confidence: float = 0.90,
    destination_category: str = "DEX-related",
) -> SemanticTransactionEvent:
    return SemanticTransactionEvent(
        wallet=WALLET_A,
        signature=signature,
        timestamp=1_700_000_000,
        event_type=event_type,
        intent=intent,
        confidence=confidence,
        sol_delta=0.0,
        token_in=[],
        token_out=[],
        counterparty=None,
        program_ids=[],
        labels=[],
        destination_category=destination_category,
        program_categories=[],
    )


def build_score(
    event: SemanticTransactionEvent,
    *,
    whale_score: float = 0.40,
    intent_score: float = 0.90,
    risk_score: float = 0.10,
    total_score: float = 0.80,
) -> EventScore:
    return EventScore(
        wallet=event.wallet,
        signature=event.signature,
        timestamp=event.timestamp,
        event_type=event.event_type,
        intent=event.intent,
        confidence=event.confidence,
        whale_score=whale_score,
        intent_score=intent_score,
        risk_score=risk_score,
        total_score=total_score,
        reasons=["test_score_reason"],
    )


class RuleAlertTests(unittest.TestCase):
    def test_probable_buy_high_score_creates_accumulation_alert(self) -> None:
        event = build_event(intent="probable_buy")
        alerts = generate_rule_alerts([event], [build_score(event)])

        alert_types = {alert.alert_type for alert in alerts}
        self.assertIn("probable_accumulation", alert_types)

    def test_probable_sell_high_score_creates_distribution_alert(self) -> None:
        event = build_event(intent="probable_sell")
        alerts = generate_rule_alerts([event], [build_score(event)])

        alert_types = {alert.alert_type for alert in alerts}
        self.assertIn("probable_distribution", alert_types)

    def test_cex_destination_high_risk_creates_cex_alert(self) -> None:
        event = build_event(
            intent="probable_sell",
            destination_category="CEX-related",
        )
        score = build_score(event, risk_score=0.85)

        alerts = generate_rule_alerts([event], [score])

        cex_alert = next(
            alert
            for alert in alerts
            if alert.alert_type == "cex_deposit_risk"
        )
        self.assertEqual(cex_alert.label, "CEX Deposit Risk")
        self.assertIn("high_risk_cex_destination", cex_alert.reasons)

    def test_low_score_event_creates_no_alert(self) -> None:
        event = build_event(
            event_type="native_transfer",
            intent="transfer",
            confidence=0.40,
            destination_category="unknown",
        )
        score = build_score(
            event,
            whale_score=0.10,
            intent_score=0.20,
            risk_score=0.0,
            total_score=0.15,
        )

        self.assertEqual(generate_rule_alerts([event], [score]), [])

    def test_duplicate_signature_and_alert_type_dedupes(self) -> None:
        event = build_event(intent="probable_buy")
        score = build_score(event)

        alerts = generate_rule_alerts(
            [event, event],
            [score, score],
        )

        accumulation_alerts = [
            alert
            for alert in alerts
            if alert.alert_type == "probable_accumulation"
        ]
        self.assertEqual(len(accumulation_alerts), 1)


if __name__ == "__main__":
    unittest.main()
