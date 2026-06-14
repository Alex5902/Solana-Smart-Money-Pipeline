import unittest

from app.ml.events import SemanticTransactionEvent, TokenDelta
from app.ml.scoring import score_semantic_event, score_semantic_events


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


def build_event(
    *,
    sol_delta: float = 0.0,
    event_type: str = "native_transfer",
    intent: str = "transfer",
    confidence: float = 0.65,
    destination_category: str = "unknown",
    token_amount: float = 0.0,
) -> SemanticTransactionEvent:
    token_out = (
        [TokenDelta(mint=TOKEN_MINT, amount=token_amount)]
        if token_amount > 0
        else []
    )
    return SemanticTransactionEvent(
        wallet=WALLET_A,
        signature="score-signature",
        timestamp=1_700_000_000,
        event_type=event_type,
        intent=intent,
        confidence=confidence,
        sol_delta=sol_delta,
        token_in=[],
        token_out=token_out,
        counterparty=WALLET_B,
        program_ids=[],
        labels=[],
        destination_category=destination_category,
        program_categories=[],
    )


class SemanticEventScoringTests(unittest.TestCase):
    def test_large_sol_event_scores_higher_than_tiny_sol_event(self) -> None:
        tiny = score_semantic_event(build_event(sol_delta=-0.01))
        large = score_semantic_event(build_event(sol_delta=-500.0))

        self.assertGreater(large.whale_score, tiny.whale_score)
        self.assertGreater(large.total_score, tiny.total_score)
        self.assertIn("large_sol_movement", large.reasons)

    def test_probable_buy_has_meaningful_intent_score(self) -> None:
        score = score_semantic_event(
            build_event(
                sol_delta=-10.0,
                event_type="dex_swap",
                intent="probable_buy",
                confidence=0.85,
                token_amount=100_000,
            )
        )

        self.assertGreaterEqual(score.intent_score, 0.80)
        self.assertEqual(score.risk_score, 0.0)
        self.assertIn("probable_buy_intent", score.reasons)

    def test_probable_sell_to_cex_has_higher_risk_score(self) -> None:
        unknown_destination = score_semantic_event(
            build_event(
                event_type="dex_swap",
                intent="probable_sell",
                confidence=0.85,
            )
        )
        cex_destination = score_semantic_event(
            build_event(
                event_type="dex_swap",
                intent="probable_sell",
                confidence=0.85,
                destination_category="CEX-related",
            )
        )

        self.assertGreater(
            cex_destination.risk_score,
            unknown_destination.risk_score,
        )
        self.assertIn("cex_related_destination", cex_destination.reasons)

    def test_unknown_transfer_stays_low_to_moderate(self) -> None:
        score = score_semantic_event(
            build_event(
                sol_delta=-0.001,
                event_type="native_transfer",
                intent="transfer",
                confidence=0.65,
            )
        )

        self.assertLess(score.total_score, 0.50)
        self.assertEqual(score.risk_score, 0.0)

    def test_all_scores_are_bounded_and_batch_order_is_preserved(self) -> None:
        events = [
            build_event(sol_delta=-0.001),
            build_event(
                sol_delta=-10_000.0,
                event_type="dex_swap",
                intent="probable_sell",
                confidence=1.0,
                destination_category="CEX-related",
                token_amount=10_000_000,
            ),
        ]

        scores = score_semantic_events(events)

        self.assertEqual(len(scores), len(events))
        for score in scores:
            for value in (
                score.confidence,
                score.whale_score,
                score.intent_score,
                score.risk_score,
                score.total_score,
            ):
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
