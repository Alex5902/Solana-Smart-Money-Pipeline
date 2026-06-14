import unittest
from typing import Any

from app.core.redis import RedisStore
from app.ml.edge import WalletEdgeSummary


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"


class FakePipeline:
    def __init__(self, client: "FakeRedis") -> None:
        self.client = client
        self.operations: list[tuple[str, tuple[Any, ...]]] = []

    async def __aenter__(self) -> "FakePipeline":
        return self

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        return None

    def hset(self, *args: Any) -> "FakePipeline":
        self.operations.append(("hset", args))
        return self

    def zadd(self, *args: Any) -> "FakePipeline":
        self.operations.append(("zadd", args))
        return self

    async def execute(self) -> list[Any]:
        results: list[Any] = []
        for method_name, args in self.operations:
            results.append(await getattr(self.client, method_name)(*args))
        return results


class FakeRedis:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}
        self.sorted_sets: dict[str, dict[str, float]] = {}

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        return FakePipeline(self)

    async def hset(self, name: str, key: str, value: str) -> int:
        self.hashes.setdefault(name, {})[key] = value
        return 1

    async def hmget(
        self,
        name: str,
        keys: list[str],
    ) -> list[str | None]:
        return [self.hashes.get(name, {}).get(key) for key in keys]

    async def zadd(
        self,
        name: str,
        mapping: dict[str, float],
    ) -> int:
        self.sorted_sets.setdefault(name, {}).update(mapping)
        return len(mapping)

    async def zrevrange(
        self,
        name: str,
        start: int,
        end: int,
    ) -> list[str]:
        ranked = sorted(
            self.sorted_sets.get(name, {}).items(),
            key=lambda item: (item[1], item[0]),
            reverse=True,
        )
        return [member for member, _ in ranked[start : end + 1]]


def build_summary(wallet: str, edge_score: float) -> WalletEdgeSummary:
    return WalletEdgeSummary(
        wallet=wallet,
        events_evaluated=2,
        events_with_price=2,
        buy_events_with_price=1,
        sell_events_with_price=1,
        avg_buy_forward_return=0.1,
        avg_sell_avoided_return=0.08,
        buy_win_rate=1.0,
        sell_win_rate=1.0,
        edge_score=edge_score,
        edge_reasons=["test_edge"],
    )


class RedisWalletEdgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_saves_and_lists_edge_summaries_by_score(self) -> None:
        store = object.__new__(RedisStore)
        store.client = FakeRedis()

        await store.save_wallet_edge_summary(
            build_summary(WALLET_A, 0.25).model_dump()
        )
        await store.save_wallet_edge_summary(
            build_summary(WALLET_B, 0.85).model_dump()
        )
        summaries = await store.list_wallet_edge_summaries(100)

        self.assertEqual(summaries[0]["wallet"], WALLET_B)
        self.assertIn(
            WALLET_A,
            store.client.hashes["solana:wallet:edge"],
        )
        self.assertEqual(
            store.client.sorted_sets[
                "solana:wallet:edge:index"
            ][WALLET_B],
            0.85,
        )


if __name__ == "__main__":
    unittest.main()
