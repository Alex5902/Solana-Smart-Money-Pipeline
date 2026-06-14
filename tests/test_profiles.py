import unittest

from app.ml.events import SemanticTransactionEvent, TokenDelta
from app.ml.profiles import update_wallet_profile, update_wallet_profiles
from app.ml.scoring import score_semantic_event


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


def build_event(
    *,
    timestamp: int = 1_700_000_000,
    sol_delta: float = -1.0,
    event_type: str = "dex_swap",
    intent: str = "probable_buy",
    destination_category: str = "DEX-related",
    labels: list[str] | None = None,
    token_mint: str | None = TOKEN_MINT,
) -> SemanticTransactionEvent:
    return SemanticTransactionEvent(
        wallet=WALLET_A,
        signature=f"profile-{timestamp}",
        timestamp=timestamp,
        event_type=event_type,
        intent=intent,
        confidence=0.85,
        sol_delta=sol_delta,
        token_in=(
            [TokenDelta(mint=token_mint, amount=100.0)]
            if token_mint
            else []
        ),
        token_out=[],
        counterparty=WALLET_B,
        program_ids=[],
        labels=labels or [],
        destination_category=destination_category,
        program_categories=["dex_aggregator"]
        if destination_category == "DEX-related"
        else [],
    )


class WalletProfileTests(unittest.TestCase):
    def test_creates_new_wallet_profile(self) -> None:
        event = build_event()
        profile = update_wallet_profile(
            None,
            event,
            score_semantic_event(event),
        )

        self.assertEqual(profile.wallet, WALLET_A)
        self.assertEqual(profile.first_seen, event.timestamp)
        self.assertEqual(profile.last_seen, event.timestamp)
        self.assertEqual(profile.event_count, 1)
        self.assertEqual(profile.buy_count, 1)
        self.assertEqual(profile.dex_event_count, 1)

    def test_repeated_buys_increase_counts(self) -> None:
        events = [
            build_event(timestamp=1_700_000_000 + index)
            for index in range(4)
        ]
        first_profile = update_wallet_profile(
            None,
            events[0],
            score_semantic_event(events[0]),
        )
        profiles = update_wallet_profiles(
            events,
            [score_semantic_event(event) for event in events],
        )

        self.assertEqual(len(profiles), 1)
        self.assertEqual(profiles[0].event_count, 4)
        self.assertEqual(profiles[0].buy_count, 4)
        self.assertEqual(profiles[0].dex_event_count, 4)
        self.assertGreater(
            profiles[0].profile_score,
            first_profile.profile_score,
        )

    def test_large_sol_movement_increases_profile_score(self) -> None:
        tiny_event = build_event(sol_delta=-0.01, token_mint=None)
        large_event = build_event(sol_delta=-1_000.0, token_mint=None)

        tiny_profile = update_wallet_profile(
            None,
            tiny_event,
            score_semantic_event(tiny_event),
        )
        large_profile = update_wallet_profile(
            None,
            large_event,
            score_semantic_event(large_event),
        )

        self.assertGreater(
            large_profile.profile_score,
            tiny_profile.profile_score,
        )
        self.assertIn(
            "large_observed_sol_movement",
            large_profile.profile_reasons,
        )

    def test_tracks_labels_and_tokens(self) -> None:
        first = build_event(
            labels=["Jupiter Aggregator", "stablecoin_flow"],
        )
        second = build_event(
            timestamp=1_700_000_001,
            labels=["deterministic_swap_pattern"],
        )
        profile = update_wallet_profile(
            None,
            first,
            score_semantic_event(first),
        )
        profile = update_wallet_profile(
            profile,
            second,
            score_semantic_event(second),
        )

        self.assertIn("Jupiter Aggregator", profile.top_labels)
        self.assertIn("deterministic_swap_pattern", profile.top_labels)
        self.assertIn(TOKEN_MINT, profile.top_tokens)

    def test_all_profile_scores_stay_bounded(self) -> None:
        profile = None
        for index in range(50):
            event = build_event(
                timestamp=1_700_000_000 + index,
                sol_delta=-10_000.0,
                destination_category=(
                    "CEX-related"
                    if index % 2
                    else "DEX-related"
                ),
            )
            profile = update_wallet_profile(
                profile,
                event,
                score_semantic_event(event),
            )

        self.assertIsNotNone(profile)
        assert profile is not None
        for value in (
            profile.avg_whale_score,
            profile.avg_intent_score,
            profile.avg_risk_score,
            profile.avg_total_score,
            profile.profile_score,
        ):
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
