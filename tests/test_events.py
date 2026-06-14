import unittest

from app.ml.events import USDC_MINT, extract_semantic_events


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"
TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"


class SemanticEventTests(unittest.TestCase):
    def test_extracts_native_sol_transfer_for_sender_and_recipient(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "native-signature",
                    "timestamp": 1_700_000_000,
                    "fee": 5_000,
                    "feePayer": WALLET_A,
                    "nativeTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "amount": 1_000_000_000,
                        }
                    ],
                }
            ]
        )

        sender = next(event for event in events if event.wallet == WALLET_A)
        recipient = next(event for event in events if event.wallet == WALLET_B)

        self.assertEqual(sender.event_type, "native_transfer")
        self.assertEqual(sender.intent, "transfer")
        self.assertAlmostEqual(sender.sol_delta, -1.000005)
        self.assertEqual(sender.counterparty, WALLET_B)
        self.assertAlmostEqual(sender.confidence, 0.65)
        self.assertAlmostEqual(recipient.sol_delta, 1.0)

    def test_aggregates_explicit_token_transfer_by_mint(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "token-signature",
                    "timestamp": 1_700_000_001,
                    "fee": 5_000,
                    "feePayer": WALLET_A,
                    "instructions": [{"programId": TOKEN_PROGRAM}],
                    "tokenTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "mint": TOKEN_MINT,
                            "tokenAmount": 12.5,
                            "symbol": "BONK",
                        },
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "mint": TOKEN_MINT,
                            "tokenAmount": 2.5,
                            "symbol": "BONK",
                        },
                    ],
                }
            ]
        )

        sender = next(event for event in events if event.wallet == WALLET_A)

        self.assertEqual(sender.event_type, "token_transfer")
        self.assertEqual(sender.intent, "transfer")
        self.assertEqual(len(sender.token_out), 1)
        self.assertAlmostEqual(sender.token_out[0].amount, 15.0)
        self.assertEqual(sender.token_out[0].symbol, "BONK")
        self.assertEqual(sender.program_ids, [TOKEN_PROGRAM])

    def test_detects_probable_buy_from_stablecoin_outflow(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "buy-signature",
                    "timestamp": 1_700_000_002,
                    "tokenBalanceChanges": [
                        {
                            "userAccount": WALLET_A,
                            "tokenAccount": WALLET_B,
                            "mint": USDC_MINT,
                            "rawTokenAmount": {
                                "tokenAmount": "-25000000",
                                "decimals": 6,
                            },
                        },
                        {
                            "userAccount": WALLET_A,
                            "mint": TOKEN_MINT,
                            "rawTokenAmount": {
                                "tokenAmount": "100000000",
                                "decimals": 6,
                            },
                        },
                    ],
                }
            ]
        )

        event = events[0]
        self.assertEqual(event.event_type, "dex_swap")
        self.assertEqual(event.intent, "probable_buy")
        self.assertAlmostEqual(event.confidence, 0.85)
        self.assertAlmostEqual(event.token_out[0].amount, 25.0)
        self.assertAlmostEqual(event.token_in[0].amount, 100.0)

    def test_detects_probable_sell_from_nested_balance_changes(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "sell-signature",
                    "timestamp": 1_700_000_003,
                    "accountData": [
                        {
                            "account": WALLET_A,
                            "tokenBalanceChanges": [
                                {
                                    "userAccount": WALLET_A,
                                    "mint": TOKEN_MINT,
                                    "rawTokenAmount": {
                                        "tokenAmount": "-50000000",
                                        "decimals": 6,
                                    },
                                },
                                {
                                    "userAccount": WALLET_A,
                                    "mint": USDC_MINT,
                                    "rawTokenAmount": {
                                        "tokenAmount": "12000000",
                                        "decimals": 6,
                                    },
                                },
                            ],
                        }
                    ],
                }
            ]
        )

        event = events[0]
        self.assertEqual(event.event_type, "dex_swap")
        self.assertEqual(event.intent, "probable_sell")
        self.assertAlmostEqual(event.token_out[0].amount, 50.0)
        self.assertAlmostEqual(event.token_in[0].amount, 12.0)

    def test_treats_native_balance_change_as_ambiguous_evidence(self) -> None:
        events = extract_semantic_events(
            [
                {
                    "signature": "balance-signature",
                    "timestamp": 1_700_000_004,
                    "accountData": [
                        {
                            "account": WALLET_A,
                            "nativeBalanceChange": -12_345,
                        }
                    ],
                }
            ]
        )

        event = events[0]
        self.assertEqual(event.event_type, "balance_change")
        self.assertEqual(event.intent, "unknown")
        self.assertAlmostEqual(event.confidence, 0.35)
        self.assertAlmostEqual(event.sol_delta, -0.000012345)
        self.assertEqual(event.token_in, [])
        self.assertEqual(event.token_out, [])

    def test_deduplicates_repeated_webhook_transactions(self) -> None:
        transaction = {
            "signature": "duplicate-signature",
            "timestamp": 1_700_000_005,
            "nativeTransfers": [
                {
                    "fromUserAccount": WALLET_A,
                    "toUserAccount": WALLET_B,
                    "amount": 1_000_000,
                }
            ],
        }

        events = extract_semantic_events([transaction, transaction])

        self.assertEqual(len(events), 2)
        self.assertEqual({event.wallet for event in events}, {WALLET_A, WALLET_B})


if __name__ == "__main__":
    unittest.main()
