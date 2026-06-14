import json
import math
import unittest
from pathlib import Path
from typing import Any

from app.ml.events import SemanticTransactionEvent, extract_semantic_events
from app.ml.features import WalletTransaction, extract_wallet_transactions
from app.ml.rules import RuleAlert, generate_rule_alerts
from app.ml.scoring import EventScore, score_semantic_events


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "helius"
WALLET_A = "4vJ9JU1bJJE96FWSJKvHsmmFADCg4gpZQff4P3bkLKi"
WALLET_B = "8qbHbw2BbbTHBW1sbeqakYXVKRQM8Ne7pLK7m6CVfeR"
WALLET_C = "CktRuQ2mttgRGkXJtyksdKHjUdc2C4TgDzyB98oEzy8"
WALLET_D = "GgBaCs3NCBuZN12kCJgAW63ydqohFkHEdfdEXBPzLHq"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


def load_fixture(name: str) -> Any:
    return json.loads(
        (FIXTURE_DIR / name).read_text(encoding="utf-8")
    )


def run_pipeline(
    name: str,
) -> tuple[
    list[WalletTransaction],
    list[SemanticTransactionEvent],
    list[EventScore],
    list[RuleAlert],
]:
    payload = load_fixture(name)
    wallet_transactions = extract_wallet_transactions(payload)
    semantic_events = extract_semantic_events(payload)
    scores = score_semantic_events(semantic_events)
    alerts = generate_rule_alerts(semantic_events, scores)
    return wallet_transactions, semantic_events, scores, alerts


class HeliusFixtureValidationTests(unittest.TestCase):
    def test_native_transfer_sender_and_receiver_behavior(self) -> None:
        wallet_transactions, events, _, _ = run_pipeline(
            "native_transfer.json"
        )
        sender = next(event for event in events if event.wallet == WALLET_A)
        receiver = next(event for event in events if event.wallet == WALLET_B)

        self.assertEqual(len(wallet_transactions), 1)
        self.assertEqual(wallet_transactions[0].wallet, WALLET_A)
        self.assertEqual(
            wallet_transactions[0].gross_amount_lamports,
            2_500_000_000,
        )
        self.assertEqual(wallet_transactions[0].fee_lamports, 5_000)
        self.assertEqual(sender.event_type, "native_transfer")
        self.assertEqual(sender.intent, "transfer")
        self.assertAlmostEqual(sender.sol_delta, -2.500005)
        self.assertAlmostEqual(receiver.sol_delta, 2.5)
        self.assertEqual(sender.counterparty, WALLET_B)
        self.assertEqual(receiver.counterparty, WALLET_A)

    def test_token_transfer_does_not_fake_buy_or_sell(self) -> None:
        wallet_transactions, events, _, alerts = run_pipeline(
            "token_transfer.json"
        )
        sender = next(event for event in events if event.wallet == WALLET_A)
        receiver = next(event for event in events if event.wallet == WALLET_B)

        self.assertEqual(wallet_transactions, [])
        self.assertEqual(sender.event_type, "token_transfer")
        self.assertEqual(receiver.event_type, "token_transfer")
        self.assertEqual(sender.intent, "transfer")
        self.assertEqual(receiver.intent, "transfer")
        self.assertEqual(sender.token_out[0].mint, TOKEN_MINT)
        self.assertAlmostEqual(sender.token_out[0].amount, 125.5)
        self.assertAlmostEqual(receiver.token_in[0].amount, 125.5)
        self.assertNotIn(
            "probable_accumulation",
            {alert.alert_type for alert in alerts},
        )
        self.assertNotIn(
            "probable_distribution",
            {alert.alert_type for alert in alerts},
        )

    def test_jupiter_buy_produces_probable_buy(self) -> None:
        wallet_transactions, events, _, alerts = run_pipeline(
            "jupiter_swap_buy.json"
        )
        buyer = next(event for event in events if event.wallet == WALLET_A)

        self.assertEqual(len(wallet_transactions), 1)
        self.assertEqual(wallet_transactions[0].wallet, WALLET_A)
        self.assertEqual(buyer.event_type, "dex_swap")
        self.assertEqual(buyer.intent, "probable_buy")
        self.assertLess(buyer.sol_delta, 0)
        self.assertEqual(buyer.token_in[0].mint, TOKEN_MINT)
        self.assertEqual(buyer.destination_category, "DEX-related")
        self.assertIn("Jupiter Aggregator v6", buyer.labels)
        self.assertIn(
            "probable_accumulation",
            {
                alert.alert_type
                for alert in alerts
                if alert.wallet == WALLET_A
            },
        )

    def test_jupiter_sell_produces_probable_sell(self) -> None:
        wallet_transactions, events, _, alerts = run_pipeline(
            "jupiter_swap_sell.json"
        )
        seller = next(event for event in events if event.wallet == WALLET_A)

        self.assertEqual(len(wallet_transactions), 1)
        self.assertEqual(wallet_transactions[0].wallet, WALLET_C)
        self.assertEqual(seller.event_type, "dex_swap")
        self.assertEqual(seller.intent, "probable_sell")
        self.assertGreater(seller.sol_delta, 0)
        self.assertEqual(seller.token_out[0].mint, TOKEN_MINT)
        self.assertEqual(seller.destination_category, "DEX-related")
        self.assertIn("Jupiter Aggregator v6", seller.labels)
        self.assertIn(
            "probable_distribution",
            {
                alert.alert_type
                for alert in alerts
                if alert.wallet == WALLET_A
            },
        )

    def test_ambiguous_balance_change_remains_low_confidence(self) -> None:
        wallet_transactions, events, scores, alerts = run_pipeline(
            "ambiguous_balance_change.json"
        )

        self.assertEqual(wallet_transactions, [])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_type, "balance_change")
        self.assertEqual(events[0].intent, "unknown")
        self.assertLessEqual(events[0].confidence, 0.35)
        self.assertLess(scores[0].total_score, 0.50)
        self.assertEqual(alerts, [])

    def test_multi_wallet_transaction_keeps_wallet_flows_separate(self) -> None:
        wallet_transactions, events, _, _ = run_pipeline(
            "multi_wallet_transaction.json"
        )
        outgoing = {
            transaction.wallet: transaction.gross_amount_lamports
            for transaction in wallet_transactions
        }
        events_by_wallet = {event.wallet: event for event in events}

        self.assertEqual(
            outgoing,
            {
                WALLET_A: 3_000_000_000,
                WALLET_C: 2_000_000_000,
            },
        )
        self.assertEqual(
            set(events_by_wallet),
            {WALLET_A, WALLET_B, WALLET_C, WALLET_D},
        )
        self.assertAlmostEqual(events_by_wallet[WALLET_A].sol_delta, -3.000005)
        self.assertAlmostEqual(events_by_wallet[WALLET_B].sol_delta, 3.0)
        self.assertAlmostEqual(events_by_wallet[WALLET_C].sol_delta, -2.0)
        self.assertAlmostEqual(events_by_wallet[WALLET_D].sol_delta, 2.0)
        self.assertEqual(events_by_wallet[WALLET_A].token_out[0].mint, TOKEN_MINT)
        self.assertEqual(events_by_wallet[WALLET_D].token_in[0].mint, TOKEN_MINT)

    def test_all_fixtures_produce_finite_bounded_values(self) -> None:
        fixture_names = sorted(
            path.name
            for path in FIXTURE_DIR.glob("*.json")
        )
        self.assertEqual(len(fixture_names), 6)

        for fixture_name in fixture_names:
            with self.subTest(fixture=fixture_name):
                _, events, scores, alerts = run_pipeline(fixture_name)
                self.assertTrue(events)
                self.assertEqual(len(scores), len(events))

                for event in events:
                    self.assertTrue(math.isfinite(event.sol_delta))
                    self.assertGreaterEqual(event.confidence, 0.0)
                    self.assertLessEqual(event.confidence, 1.0)
                    for delta in event.token_in + event.token_out:
                        self.assertTrue(math.isfinite(delta.amount))
                        self.assertGreaterEqual(delta.amount, 0.0)

                for score in scores:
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
                    self.assertTrue(math.isfinite(alert.timestamp))
                    self.assertTrue(math.isfinite(alert.confidence))
                    self.assertTrue(math.isfinite(alert.score))
                    self.assertGreaterEqual(alert.confidence, 0.0)
                    self.assertLessEqual(alert.confidence, 1.0)
                    self.assertGreaterEqual(alert.score, 0.0)
                    self.assertLessEqual(alert.score, 1.0)


if __name__ == "__main__":
    unittest.main()
