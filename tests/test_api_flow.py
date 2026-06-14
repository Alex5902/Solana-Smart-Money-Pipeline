import unittest
from typing import Any
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import SecretStr

from app.main import (
    list_accumulation,
    list_alerts,
    list_distribution,
    list_edge,
    list_quality_records,
    list_wallets,
    radar,
    recompute_edge,
    receive_webhook,
    require_webhook_secret,
    settings,
)
from app.ml.edge import WalletEdgeSummary
from app.ml.events import SemanticTransactionEvent
from app.ml.features import WalletFeatures, WalletTransaction
from app.ml.inference import Prediction


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


class InMemoryStore:
    def __init__(self) -> None:
        self.windows: dict[str, list[WalletTransaction]] = {}
        self.alerts: dict[str, dict[str, Any]] = {}
        self.observations: list[dict[str, Any]] = []
        self.transaction_events: list[
            WalletTransaction | SemanticTransactionEvent | dict[str, Any]
        ] = []
        self.wallet_profiles: dict[str, dict[str, Any]] = {}
        self.wallet_token_positions: dict[
            tuple[str, str],
            dict[str, Any],
        ] = {}
        self.wallet_edge_summaries: dict[str, dict[str, Any]] = {}

    async def append_wallet_transactions(
        self,
        wallet: str,
        transactions: list[WalletTransaction],
    ) -> list[WalletTransaction]:
        window = self.windows.setdefault(wallet, [])
        for transaction in transactions:
            if transaction not in window:
                window.append(transaction)
        self.windows[wallet] = window[-20:]
        return self.windows[wallet]

    async def save_alert(self, alert: dict[str, Any]) -> int:
        self.alerts[alert["alert_id"]] = alert
        return len(self.alerts)

    async def save_observation(self, observation: dict[str, Any]) -> int:
        self.observations.append(observation)
        return len(self.observations)

    async def save_transaction_events(
        self,
        transactions: list[
            WalletTransaction | SemanticTransactionEvent | dict[str, Any]
        ],
    ) -> int:
        self.transaction_events.extend(transactions)
        return len(transactions)

    async def list_alerts(self, limit: int) -> list[dict[str, Any]]:
        return list(self.alerts.values())[:limit]

    async def list_observations(self, limit: int) -> list[dict[str, Any]]:
        return self.observations[:limit]

    async def list_transaction_events(self, limit: int) -> list[dict[str, Any]]:
        return [
            (
                transaction
                if isinstance(transaction, dict)
                else transaction.model_dump()
            )
            for transaction in self.transaction_events[:limit]
        ]

    async def get_wallet_profile(
        self,
        wallet: str,
    ) -> dict[str, Any] | None:
        return self.wallet_profiles.get(wallet)

    async def save_wallet_profile(self, profile: dict[str, Any]) -> None:
        self.wallet_profiles[profile["wallet"]] = profile

    async def list_wallet_profiles(self, limit: int) -> list[dict[str, Any]]:
        profiles = sorted(
            self.wallet_profiles.values(),
            key=lambda profile: (
                -float(profile["profile_score"]),
                profile["wallet"],
            ),
        )
        return profiles[:limit]

    async def get_wallet_token_position(
        self,
        wallet: str,
        mint: str,
    ) -> dict[str, Any] | None:
        return self.wallet_token_positions.get((wallet, mint))

    async def save_wallet_token_position(
        self,
        position: dict[str, Any],
    ) -> None:
        self.wallet_token_positions[
            (position["wallet"], position["mint"])
        ] = position

    async def list_accumulation_positions(
        self,
        limit: int,
    ) -> list[dict[str, Any]]:
        positions = sorted(
            self.wallet_token_positions.values(),
            key=lambda position: (
                -float(position["accumulation_score"]),
                position["wallet"],
                position["mint"],
            ),
        )
        return positions[:limit]

    async def list_distribution_positions(
        self,
        limit: int,
    ) -> list[dict[str, Any]]:
        positions = sorted(
            self.wallet_token_positions.values(),
            key=lambda position: (
                -float(position["distribution_score"]),
                position["wallet"],
                position["mint"],
            ),
        )
        return positions[:limit]

    async def save_wallet_edge_summary(
        self,
        summary: dict[str, Any],
    ) -> None:
        self.wallet_edge_summaries[summary["wallet"]] = summary

    async def list_wallet_edge_summaries(
        self,
        limit: int,
    ) -> list[dict[str, Any]]:
        summaries = sorted(
            self.wallet_edge_summaries.values(),
            key=lambda summary: (
                -float(summary["edge_score"]),
                summary["wallet"],
            ),
        )
        return summaries[:limit]


class AlwaysAnomalyDetector:
    is_ready = True

    def predict(self, features: WalletFeatures) -> Prediction:
        return Prediction(
            is_anomaly=True,
            anomaly_score=0.42,
            normality_score=-0.42,
            label="High-Intent Anomaly",
        )


class UnavailableDetector:
    is_ready = False


class ApiFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.previous_secret = settings.helius_webhook_secret
        self.previous_environment = settings.environment
        settings.helius_webhook_secret = SecretStr("test-secret")
        settings.environment = "development"

    def tearDown(self) -> None:
        settings.helius_webhook_secret = self.previous_secret
        settings.environment = self.previous_environment

    async def test_authenticated_webhook_publishes_alert_after_three_transactions(self) -> None:
        store = InMemoryStore()
        detector = AlwaysAnomalyDetector()
        payload = [
            {
                "signature": f"signature-{index}",
                "timestamp": 1_700_000_000 + index,
                "nativeTransfers": [
                    {
                        "fromUser": WALLET_A,
                        "toUser": WALLET_B,
                        "amount": 5_000_005_000,
                    }
                ],
            }
            for index in range(3)
        ]

        require_webhook_secret("test-secret")
        response = await receive_webhook(payload, store, detector)
        alerts_response = await list_alerts(store, 100)

        self.assertEqual(response["wallets_updated"], 1)
        self.assertEqual(response["wallets_evaluated"], 1)
        self.assertTrue(response["model_ready"])
        self.assertEqual(response["semantic_events_saved"], 6)
        self.assertEqual(response["wallet_profiles_updated"], 2)
        self.assertEqual(response["wallet_token_positions_updated"], 0)
        self.assertEqual(len(response["flagged_wallets"]), 1)
        self.assertEqual(alerts_response["count"], 1)
        self.assertAlmostEqual(
            alerts_response["alerts"][0]["net_capital_velocity"],
            7.5,
        )

    async def test_model_unavailable_still_saves_raw_transactions(self) -> None:
        store = InMemoryStore()
        response = await receive_webhook(
            [
                {
                    "signature": "signature-1",
                    "timestamp": 1_700_000_000,
                    "nativeTransfers": [
                        {
                            "fromUser": WALLET_A,
                            "toUser": WALLET_B,
                            "amount": 1_000_005_000,
                        }
                    ],
                }
            ],
            store,
            UnavailableDetector(),
        )

        self.assertEqual(response["status"], "accepted")
        self.assertFalse(response["model_ready"])
        self.assertEqual(response["rule_alerts_created"], 0)
        self.assertEqual(response["semantic_events_saved"], 2)
        self.assertEqual(response["wallet_profiles_updated"], 2)
        self.assertEqual(response["wallet_token_positions_updated"], 0)
        self.assertEqual(response["raw_transactions_saved"], 2)
        self.assertEqual(response["wallets_evaluated"], 0)
        self.assertEqual(response["flagged_wallets"], [])
        self.assertEqual(len(store.transaction_events), 2)
        self.assertTrue(
            all(
                isinstance(event, dict)
                and "whale_score" in event
                and "intent_score" in event
                and "risk_score" in event
                and "total_score" in event
                and "score_reasons" in event
                for event in store.transaction_events
            )
        )

    async def test_rule_alerts_are_saved_when_model_is_unavailable(self) -> None:
        store = InMemoryStore()
        response = await receive_webhook(
            [
                {
                    "signature": "high-score-signature",
                    "timestamp": 1_700_000_050,
                    "nativeTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "amount": 1_000_000_000_000,
                        }
                    ],
                    "tokenTransfers": [
                        {
                            "fromUserAccount": WALLET_B,
                            "toUserAccount": WALLET_A,
                            "mint": TOKEN_MINT,
                            "tokenAmount": 1_000_000,
                        }
                    ],
                }
            ],
            store,
            UnavailableDetector(),
        )

        self.assertFalse(response["model_ready"])
        self.assertGreater(response["rule_alerts_created"], 0)
        self.assertEqual(response["wallet_token_positions_updated"], 2)
        self.assertEqual(response["flagged_wallets"], [])
        alert_types = {
            alert.get("alert_type")
            for alert in store.alerts.values()
        }
        self.assertIn("probable_accumulation", alert_types)
        self.assertIn("probable_distribution", alert_types)

    async def test_token_only_payload_populates_feed_without_ml_window(self) -> None:
        store = InMemoryStore()
        response = await receive_webhook(
            [
                {
                    "signature": "token-signature",
                    "timestamp": 1_700_000_100,
                    "tokenTransfers": [
                        {
                            "fromUserAccount": WALLET_A,
                            "toUserAccount": WALLET_B,
                            "mint": TOKEN_MINT,
                            "tokenAmount": 25,
                        }
                    ],
                }
            ],
            store,
            AlwaysAnomalyDetector(),
        )

        self.assertEqual(response["semantic_events_saved"], 2)
        self.assertEqual(response["wallet_profiles_updated"], 2)
        self.assertEqual(response["wallet_token_positions_updated"], 0)
        self.assertEqual(response["wallet_records_accepted"], 0)
        self.assertEqual(response["wallets_updated"], 0)
        self.assertEqual(response["wallets_evaluated"], 0)
        self.assertEqual(len(store.transaction_events), 2)
        self.assertTrue(
            all(
                isinstance(event, dict)
                and 0.0 <= event["total_score"] <= 1.0
                for event in store.transaction_events
            )
        )

    async def test_radar_returns_all_three_data_layers(self) -> None:
        store = InMemoryStore()
        response = await radar(store, 100)

        self.assertIn("transactions", response)
        self.assertIn("observations", response)
        self.assertIn("alerts", response)

    async def test_quality_endpoint_returns_only_flagged_records(self) -> None:
        store = InMemoryStore()
        store.transaction_events.extend(
            [
                {
                    "wallet": WALLET_A,
                    "timestamp": 1_700_000_000,
                    "event_type": "balance_change",
                    "intent": "unknown",
                    "confidence": 0.35,
                    "sol_delta": 0.0,
                    "token_in": [],
                    "token_out": [],
                    "quality_flags": [],
                },
                {
                    "wallet": WALLET_B,
                    "timestamp": 1_700_000_001,
                    "event_type": "dex_swap",
                    "intent": "probable_buy",
                    "confidence": 0.85,
                    "sol_delta": 0.0,
                    "token_in": [],
                    "token_out": [],
                    "quality_flags": [
                        "probable_buy_missing_inflow_or_spend_evidence"
                    ],
                },
            ]
        )

        response = await list_quality_records(store, 100)

        self.assertEqual(response["count"], 1)
        self.assertEqual(response["transactions"][0]["wallet"], WALLET_B)

    async def test_wallets_endpoint_returns_profiles_by_score(self) -> None:
        store = InMemoryStore()
        low_profile = {
            "wallet": WALLET_A,
            "first_seen": 1_700_000_000,
            "last_seen": 1_700_000_000,
            "profile_score": 0.2,
        }
        high_profile = {
            "wallet": WALLET_B,
            "first_seen": 1_700_000_001,
            "last_seen": 1_700_000_001,
            "profile_score": 0.8,
        }
        await store.save_wallet_profile(low_profile)
        await store.save_wallet_profile(high_profile)

        response = await list_wallets(store, 100)

        self.assertEqual(response["count"], 2)
        self.assertEqual(response["wallets"][0]["wallet"], WALLET_B)

    async def test_token_position_endpoints_return_score_order(self) -> None:
        store = InMemoryStore()
        await store.save_wallet_token_position(
            {
                "wallet": WALLET_A,
                "mint": TOKEN_MINT,
                "accumulation_score": 0.8,
                "distribution_score": 0.2,
            }
        )
        await store.save_wallet_token_position(
            {
                "wallet": WALLET_B,
                "mint": TOKEN_MINT,
                "accumulation_score": 0.3,
                "distribution_score": 0.9,
            }
        )

        accumulation = await list_accumulation(store, 100)
        distribution = await list_distribution(store, 100)

        self.assertEqual(accumulation["count"], 2)
        self.assertEqual(accumulation["positions"][0]["wallet"], WALLET_A)
        self.assertEqual(distribution["count"], 2)
        self.assertEqual(distribution["positions"][0]["wallet"], WALLET_B)

    async def test_edge_endpoint_returns_empty_or_ranked_summaries(self) -> None:
        store = InMemoryStore()
        empty_response = await list_edge(store, 100)
        self.assertEqual(empty_response, {"count": 0, "wallets": []})

        await store.save_wallet_edge_summary(
            WalletEdgeSummary(
                wallet=WALLET_A,
                events_evaluated=1,
                events_with_price=1,
                buy_events_with_price=1,
                sell_events_with_price=0,
                avg_buy_forward_return=0.1,
                avg_sell_avoided_return=None,
                buy_win_rate=1.0,
                sell_win_rate=None,
                edge_score=0.25,
                edge_reasons=[],
            ).model_dump()
        )
        await store.save_wallet_edge_summary(
            WalletEdgeSummary(
                wallet=WALLET_B,
                events_evaluated=2,
                events_with_price=2,
                buy_events_with_price=1,
                sell_events_with_price=1,
                avg_buy_forward_return=0.2,
                avg_sell_avoided_return=0.1,
                buy_win_rate=1.0,
                sell_win_rate=1.0,
                edge_score=0.75,
                edge_reasons=["repeated_priced_event_evidence"],
            ).model_dump()
        )

        response = await list_edge(store, 100)
        self.assertEqual(response["count"], 2)
        self.assertEqual(response["wallets"][0]["wallet"], WALLET_B)

    async def test_recompute_edge_is_hidden_outside_development(self) -> None:
        settings.environment = "production"

        with self.assertRaises(HTTPException) as raised:
            await recompute_edge(InMemoryStore(), 100, 86_400)

        self.assertEqual(raised.exception.status_code, 404)

    async def test_recompute_edge_uses_recent_semantic_events(self) -> None:
        store = InMemoryStore()
        event = SemanticTransactionEvent(
            wallet=WALLET_A,
            signature="edge-recompute",
            timestamp=1_700_000_000,
            event_type="dex_swap",
            intent="probable_buy",
            confidence=0.85,
            sol_delta=-5.0,
            token_in=[
                {
                    "mint": TOKEN_MINT,
                    "amount": 100.0,
                }
            ],
            token_out=[],
            counterparty=None,
            program_ids=[],
            labels=[],
        )
        store.transaction_events.append(event.model_dump())
        expected_summary = WalletEdgeSummary(
            wallet=WALLET_A,
            events_evaluated=1,
            events_with_price=0,
            buy_events_with_price=0,
            sell_events_with_price=0,
            avg_buy_forward_return=None,
            avg_sell_avoided_return=None,
            buy_win_rate=None,
            sell_win_rate=None,
            edge_score=0.0,
            edge_reasons=["local_price_data_unavailable"],
        )

        with patch(
            "app.main.summarize_wallet_edge",
            return_value=expected_summary,
        ) as summarize:
            response = await recompute_edge(store, 100, 86_400)

        self.assertEqual(response["semantic_events_evaluated"], 1)
        self.assertEqual(response["wallets_recomputed"], 1)
        self.assertIn(WALLET_A, store.wallet_edge_summaries)
        summarize.assert_called_once()

    async def test_accepts_bearer_authorization(self) -> None:
        require_webhook_secret("Bearer test-secret")

    async def test_rejects_invalid_authorization(self) -> None:
        with self.assertRaises(HTTPException) as raised:
            require_webhook_secret("wrong-secret")
        self.assertEqual(raised.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
