import unittest

from app.ml.features import (
    WalletTransaction,
    calculate_wallet_features,
    extract_wallet_transactions,
)


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
WALLET_C = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
WALLET_D = "Vote111111111111111111111111111111111111111"


class FeatureEngineeringTests(unittest.TestCase):
    def test_extracts_helius_transfers_and_deducts_one_fee_per_wallet_transaction(self) -> None:
        records = extract_wallet_transactions(
            [
                {
                    "signature": "signature-1",
                    "timestamp": 1_700_000_000,
                    "fee": 5_000,
                    "feePayer": WALLET_A,
                    "nativeTransfers": [
                        {"fromUser": WALLET_A, "toUser": WALLET_B, "amount": 12_000},
                        {"fromUser": WALLET_A, "toUser": WALLET_C, "amount": 8_000},
                        {"fromUser": WALLET_D, "toUser": WALLET_A, "amount": 1_000},
                    ],
                }
            ]
        )

        self.assertEqual(len(records), 2)
        wallet_a = next(record for record in records if record.wallet == WALLET_A)
        self.assertEqual(wallet_a.gross_amount_lamports, 20_000)
        self.assertEqual(wallet_a.fee_lamports, 5_000)
        self.assertEqual(wallet_a.net_amount_lamports, 15_000)

    def test_calculates_fee_aware_net_velocity(self) -> None:
        transactions = [
            WalletTransaction(
                wallet=WALLET_A,
                gross_amount_lamports=1_000_005_000,
                fee_lamports=5_000,
                net_amount_lamports=1_000_000_000,
                timestamp=100,
            ),
            WalletTransaction(
                wallet=WALLET_A,
                gross_amount_lamports=2_000_005_000,
                fee_lamports=5_000,
                net_amount_lamports=2_000_000_000,
                timestamp=110,
            ),
            WalletTransaction(
                wallet=WALLET_A,
                gross_amount_lamports=3_000_005_000,
                fee_lamports=5_000,
                net_amount_lamports=3_000_000_000,
                timestamp=130,
            ),
        ]

        features = calculate_wallet_features(transactions)

        self.assertIsNotNone(features)
        assert features is not None
        self.assertAlmostEqual(features.interval_variance, 25.0)
        self.assertAlmostEqual(features.net_capital_velocity, 0.2)
        self.assertGreater(features.sizing_cv, 0)

    def test_requires_at_least_three_transactions(self) -> None:
        transaction = WalletTransaction(
            wallet=WALLET_A,
            gross_amount_lamports=10_000,
            fee_lamports=5_000,
            net_amount_lamports=5_000,
            timestamp=100,
        )
        self.assertIsNone(calculate_wallet_features([transaction, transaction]))


if __name__ == "__main__":
    unittest.main()
