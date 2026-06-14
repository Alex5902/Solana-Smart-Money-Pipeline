import unittest

from app.ml.events import extract_semantic_events


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
JUPITER_V6 = "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4"
UNKNOWN_PROGRAM = "Vote111111111111111111111111111111111111111"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"
TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"


class SemanticEventLabelingTests(unittest.TestCase):
    def test_known_program_enriches_event_and_destination(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "jupiter-signature",
                    "timestamp": 1_700_000_000,
                    "instructions": [{"programId": JUPITER_V6}],
                    "tokenTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "mint": TOKEN_MINT,
                            "tokenAmount": 10,
                        }
                    ],
                }
            ]
        )

        event = next(item for item in events if item.wallet == WALLET_A)

        self.assertIn("Jupiter Aggregator v6", event.labels)
        self.assertEqual(event.program_categories, ["dex_aggregator"])
        self.assertEqual(event.destination_category, "DEX-related")

    def test_known_counterparty_enriches_destination(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "counterparty-signature",
                    "timestamp": 1_700_000_001,
                    "nativeTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": JUPITER_V6,
                            "amount": 1_000_000,
                        }
                    ],
                }
            ]
        )

        event = next(item for item in events if item.wallet == WALLET_A)

        self.assertIn("Jupiter Aggregator v6", event.labels)
        self.assertEqual(event.destination_category, "DEX-related")
        self.assertEqual(event.program_categories, [])

    def test_unknown_program_does_not_create_fake_classification(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "unknown-program-signature",
                    "timestamp": 1_700_000_002,
                    "instructions": [{"programId": UNKNOWN_PROGRAM}],
                    "nativeTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "amount": 1_000_000,
                        }
                    ],
                }
            ]
        )

        event = next(item for item in events if item.wallet == WALLET_A)

        self.assertEqual(event.destination_category, "unknown")
        self.assertEqual(event.program_categories, [])
        self.assertNotIn("DEX-related", event.labels)
        self.assertNotIn("CEX-related", event.labels)

    def test_token_program_only_remains_unknown_destination(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "token-program-signature",
                    "timestamp": 1_700_000_003,
                    "instructions": [{"programId": TOKEN_PROGRAM}],
                    "tokenTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "mint": TOKEN_MINT,
                            "tokenAmount": 1,
                        }
                    ],
                }
            ]
        )

        event = next(item for item in events if item.wallet == WALLET_A)

        self.assertIn("Token Program", event.labels)
        self.assertEqual(event.program_categories, ["token_program"])
        self.assertEqual(event.destination_category, "unknown")


if __name__ == "__main__":
    unittest.main()
