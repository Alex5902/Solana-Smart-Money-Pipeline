import unittest
from typing import Any

from app.core.redis import RedisStore
from app.ml.token_memory import WalletTokenPosition


WALLET_A = "11111111111111111111111111111111"
WALLET_B = "So11111111111111111111111111111111111111112"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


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

    async def hget(self, name: str, key: str) -> str | None:
        return self.hashes.get(name, {}).get(key)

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


def build_position(
    wallet: str,
    accumulation_score: float,
    distribution_score: float,
) -> WalletTokenPosition:
    return WalletTokenPosition(
        wallet=wallet,
        mint=TOKEN_MINT,
        first_seen=1_700_000_000,
        last_seen=1_700_000_001,
        accumulation_score=accumulation_score,
        distribution_score=distribution_score,
    )


class RedisWalletTokenMemoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_saves_and_lists_both_position_rankings(self) -> None:
        store = object.__new__(RedisStore)
        store.client = FakeRedis()

        await store.save_wallet_token_position(
            build_position(WALLET_A, 0.80, 0.20).model_dump()
        )
        await store.save_wallet_token_position(
            build_position(WALLET_B, 0.30, 0.90).model_dump()
        )

        loaded = await store.get_wallet_token_position(
            WALLET_A,
            TOKEN_MINT,
        )
        accumulation = await store.list_accumulation_positions(100)
        distribution = await store.list_distribution_positions(100)
        position_id = f"{WALLET_A}:{TOKEN_MINT}"

        self.assertIsNotNone(loaded)
        self.assertEqual(accumulation[0]["wallet"], WALLET_A)
        self.assertEqual(distribution[0]["wallet"], WALLET_B)
        self.assertIn(
            position_id,
            store.client.hashes["solana:wallet_token:positions"],
        )
        self.assertEqual(
            store.client.sorted_sets[
                "solana:wallet_token:accumulation:index"
            ][position_id],
            0.80,
        )
        self.assertEqual(
            store.client.sorted_sets[
                "solana:wallet_token:distribution:index"
            ][position_id],
            0.20,
        )


if __name__ == "__main__":
    unittest.main()
