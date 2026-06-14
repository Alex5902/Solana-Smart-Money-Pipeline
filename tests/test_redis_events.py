import unittest

from app.core.redis import RedisStore
from app.ml.events import SemanticTransactionEvent, TokenDelta
from app.ml.features import WalletTransaction


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


class RedisTransactionEventTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = object.__new__(RedisStore)

    def test_serializes_semantic_event_and_builds_semantic_id(self) -> None:
        event = SemanticTransactionEvent(
            wallet=WALLET_A,
            signature="semantic-signature",
            timestamp=1_700_000_000,
            event_type="dex_swap",
            intent="probable_buy",
            confidence=0.85,
            sol_delta=-1.5,
            token_in=[TokenDelta(mint=TOKEN_MINT, amount=100)],
            token_out=[],
            counterparty=WALLET_B,
            program_ids=[],
            labels=["deterministic_swap_pattern"],
            destination_category="DEX-related",
            program_categories=["dex_aggregator"],
        )

        record = self.store._transaction_event_record(event)

        self.assertEqual(record["event_type"], "dex_swap")
        self.assertEqual(record["intent"], "probable_buy")
        self.assertEqual(record["direction"], "mixed")
        self.assertEqual(record["token_in"][0]["mint"], TOKEN_MINT)
        self.assertEqual(record["destination_category"], "DEX-related")
        self.assertEqual(record["program_categories"], ["dex_aggregator"])
        self.assertEqual(record["quality_flags"], [])
        self.assertEqual(
            self.store._transaction_event_id(record),
            (
                f"tx:{WALLET_A}:semantic-signature:"
                "dex_swap:probable_buy"
            ),
        )

    def test_preserves_legacy_native_transfer_fields_and_id(self) -> None:
        transaction = WalletTransaction(
            wallet=WALLET_A,
            gross_amount_lamports=1_000_005_000,
            fee_lamports=5_000,
            net_amount_lamports=1_000_000_000,
            timestamp=1_700_000_000,
            signature="legacy-signature",
        )

        record = self.store._transaction_event_record(transaction)

        self.assertEqual(record["gross_amount_lamports"], 1_000_005_000)
        self.assertEqual(record["fee_lamports"], 5_000)
        self.assertEqual(record["net_amount_lamports"], 1_000_000_000)
        self.assertAlmostEqual(record["gross_amount_sol"], 1.000005)
        self.assertEqual(record["quality_flags"], [])
        self.assertEqual(
            self.store._transaction_event_id(record),
            f"tx:{WALLET_A}:legacy-signature",
        )

    def test_token_outflow_with_fee_remains_outgoing(self) -> None:
        event = SemanticTransactionEvent(
            wallet=WALLET_A,
            signature="token-transfer-signature",
            timestamp=1_700_000_000,
            event_type="token_transfer",
            intent="transfer",
            confidence=0.65,
            sol_delta=-0.000005,
            token_in=[],
            token_out=[TokenDelta(mint=TOKEN_MINT, amount=25)],
            counterparty=WALLET_B,
            program_ids=[],
            labels=["explicit_token_transfer", "transaction_fee"],
        )

        record = self.store._transaction_event_record(event)

        self.assertEqual(record["direction"], "outgoing")

    def test_preserves_semantic_score_fields(self) -> None:
        event = SemanticTransactionEvent(
            wallet=WALLET_A,
            signature="scored-signature",
            timestamp=1_700_000_000,
            event_type="dex_swap",
            intent="probable_sell",
            confidence=0.85,
            sol_delta=100.0,
            token_in=[],
            token_out=[TokenDelta(mint=TOKEN_MINT, amount=10_000)],
            counterparty=WALLET_B,
            program_ids=[],
            labels=[],
            destination_category="CEX-related",
            program_categories=[],
        )
        scored_record = event.model_dump()
        scored_record.update(
            {
                "whale_score": 0.7,
                "intent_score": 0.9,
                "risk_score": 0.8,
                "total_score": 0.78,
                "score_reasons": [
                    "probable_sell_pressure",
                    "cex_related_destination",
                ],
            }
        )

        record = self.store._transaction_event_record(scored_record)

        self.assertEqual(record["whale_score"], 0.7)
        self.assertEqual(record["intent_score"], 0.9)
        self.assertEqual(record["risk_score"], 0.8)
        self.assertEqual(record["total_score"], 0.78)
        self.assertEqual(
            record["score_reasons"],
            ["probable_sell_pressure", "cex_related_destination"],
        )


if __name__ == "__main__":
    unittest.main()
