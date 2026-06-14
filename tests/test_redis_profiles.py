import unittest
from typing import Any

from app.core.redis import RedisStore
from app.ml.profiles import WalletProfile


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
            method = getattr(self.client, method_name)
            results.append(await method(*args))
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
        return [wallet for wallet, _ in ranked[start : end + 1]]


def build_profile(wallet: str, profile_score: float) -> WalletProfile:
    return WalletProfile(
        wallet=wallet,
        first_seen=1_700_000_000,
        last_seen=1_700_000_001,
        event_count=2,
        profile_score=profile_score,
    )


class RedisWalletProfileTests(unittest.IsolatedAsyncioTestCase):
    async def test_saves_and_lists_profiles_by_score(self) -> None:
        store = object.__new__(RedisStore)
        store.client = FakeRedis()

        await store.save_wallet_profile(
            build_profile(WALLET_A, 0.20).model_dump()
        )
        await store.save_wallet_profile(
            build_profile(WALLET_B, 0.80).model_dump()
        )

        loaded = await store.get_wallet_profile(WALLET_A)
        ranked = await store.list_wallet_profiles(100)

        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded["wallet"], WALLET_A)
        self.assertEqual(ranked[0]["wallet"], WALLET_B)
        self.assertIn(
            WALLET_A,
            store.client.hashes["solana:wallet:profiles"],
        )
        self.assertEqual(
            store.client.sorted_sets[
                "solana:wallet:profiles:index"
            ][WALLET_B],
            0.80,
        )


if __name__ == "__main__":
    unittest.main()
