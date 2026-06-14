import unittest

from app.ml.events import SemanticTransactionEvent, TokenDelta
from app.ml.token_memory import (
    extract_wallet_token_updates,
    update_wallet_token_position,
)


WALLET_A = "11111111111111111111111111111111"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


def build_event(
    *,
    timestamp: int = 1_700_000_000,
    intent: str = "probable_buy",
    amount: float = 100.0,
    sol_delta: float = -5.0,
) -> SemanticTransactionEvent:
    is_buy = intent in {"probable_buy", "accumulation_candidate"}
    delta = TokenDelta(
        mint=TOKEN_MINT,
        symbol="TEST",
        amount=amount,
    )
    return SemanticTransactionEvent(
        wallet=WALLET_A,
        signature=f"token-memory-{timestamp}",
        timestamp=timestamp,
        event_type="dex_swap",
        intent=intent,
        confidence=0.85,
        sol_delta=sol_delta,
        token_in=[delta] if is_buy else [],
        token_out=[] if is_buy else [delta],
        counterparty=None,
        program_ids=[],
        labels=[],
        destination_category="DEX-related",
        program_categories=["dex_aggregator"],
    )


class WalletTokenMemoryTests(unittest.TestCase):
    def test_probable_buy_increases_accumulation(self) -> None:
        event = build_event()
        position = update_wallet_token_position(None, event)

        self.assertEqual(position.buy_events, 1)
        self.assertEqual(position.token_in_amount, 100.0)
        self.assertEqual(position.net_token_amount, 100.0)
        self.assertEqual(position.sol_spent_estimate, 5.0)
        self.assertGreater(position.accumulation_score, 0.0)

    def test_probable_sell_increases_distribution(self) -> None:
        event = build_event(
            intent="probable_sell",
            amount=40.0,
            sol_delta=3.0,
        )
        position = update_wallet_token_position(None, event)

        self.assertEqual(position.sell_events, 1)
        self.assertEqual(position.token_out_amount, 40.0)
        self.assertEqual(position.net_token_amount, -40.0)
        self.assertEqual(position.sol_received_estimate, 3.0)
        self.assertGreater(position.distribution_score, 0.0)

    def test_net_token_amount_updates_across_buys_and_sells(self) -> None:
        buy = build_event(amount=100.0)
        sell = build_event(
            timestamp=1_700_000_001,
            intent="probable_sell",
            amount=35.0,
            sol_delta=2.0,
        )
        position = update_wallet_token_position(None, buy)
        position = update_wallet_token_position(position, sell)

        self.assertEqual(position.token_in_amount, 100.0)
        self.assertEqual(position.token_out_amount, 35.0)
        self.assertEqual(position.net_token_amount, 65.0)
        self.assertEqual(position.net_sol_flow, -3.0)

    def test_scores_remain_bounded(self) -> None:
        position = None
        for index in range(50):
            event = build_event(
                timestamp=1_700_000_000 + index,
                intent=(
                    "probable_buy"
                    if index % 2 == 0
                    else "probable_sell"
                ),
                amount=10_000_000.0,
                sol_delta=-10_000.0 if index % 2 == 0 else 10_000.0,
            )
            position = update_wallet_token_position(position, event)

        self.assertIsNotNone(position)
        assert position is not None
        self.assertGreaterEqual(position.accumulation_score, 0.0)
        self.assertLessEqual(position.accumulation_score, 1.0)
        self.assertGreaterEqual(position.distribution_score, 0.0)
        self.assertLessEqual(position.distribution_score, 1.0)

    def test_repeated_events_increase_scores(self) -> None:
        events = [
            build_event(timestamp=1_700_000_000 + index)
            for index in range(4)
        ]
        first = update_wallet_token_position(None, events[0])
        repeated = extract_wallet_token_updates(events)[0]

        self.assertEqual(repeated.buy_events, 4)
        self.assertGreater(
            repeated.accumulation_score,
            first.accumulation_score,
        )
        self.assertIn(
            "repeated_token_accumulation",
            repeated.position_reasons,
        )


if __name__ == "__main__":
    unittest.main()
