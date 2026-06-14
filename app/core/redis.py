# Redis persistence layer. It stores:
# 1. rolling wallet transaction windows
# 2. anomaly alerts
# 3. generic "observations"/radar records
# 4. raw live transaction events for the dashboard

# TO DOs:
# 1. Maybe dedupe by signature not json in append_window_script
# 2. May want to validate wallet here too

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from redis.asyncio import Redis
import asyncio
from redis.exceptions import RedisError

from app.core.config import Settings
from app.ml.edge import WalletEdgeSummary
from app.ml.events import SemanticTransactionEvent
from app.ml.features import WalletTransaction
from app.ml.profiles import WalletProfile
from app.ml.quality import quality_flags_for_transaction_record
from app.ml.token_memory import WalletTokenPosition


LAMPORTS_PER_SOL = 1_000_000_000


# a ppend new wallet transactions to a Redis list
# dedupe exact duplicates
# keep only the last N transactions
# refresh the TTL
# return the updated window
APPEND_WINDOW_SCRIPT = """
local key = KEYS[1]
local window_size = tonumber(ARGV[#ARGV - 1])
local ttl_seconds = tonumber(ARGV[#ARGV])
local current = redis.call('LRANGE', key, 0, -1)

for argument_index = 1, #ARGV - 2 do
  local candidate = ARGV[argument_index]
  local already_present = false
  for _, stored in ipairs(current) do
    if stored == candidate then
      already_present = true
      break
    end
  end
  if not already_present then
    redis.call('RPUSH', key, candidate)
    table.insert(current, candidate)
  end
end

redis.call('LTRIM', key, -window_size, -1)
redis.call('EXPIRE', key, ttl_seconds)
return redis.call('LRANGE', key, 0, -1)
"""


# saving alerts, observations, and transaction events
SAVE_RECORD_SCRIPT = """
local index_key = KEYS[1]
local data_key = KEYS[2]
local record_id = ARGV[1]
local serialized_record = ARGV[2]
local timestamp = tonumber(ARGV[3])
local max_records = tonumber(ARGV[4])
local ttl_seconds = tonumber(ARGV[5])
local stale_before = tonumber(ARGV[6])

local stale_ids = redis.call('ZRANGEBYSCORE', index_key, '-inf', stale_before)
if #stale_ids > 0 then
  redis.call('ZREM', index_key, unpack(stale_ids))
  redis.call('HDEL', data_key, unpack(stale_ids))
end

redis.call('ZADD', index_key, timestamp, record_id)
redis.call('HSET', data_key, record_id, serialized_record)

local overflow = redis.call('ZCARD', index_key) - max_records
if overflow > 0 then
  local oldest_ids = redis.call('ZRANGE', index_key, 0, overflow - 1)
  if #oldest_ids > 0 then
    redis.call('ZREM', index_key, unpack(oldest_ids))
    redis.call('HDEL', data_key, unpack(oldest_ids))
  end
end

redis.call('EXPIRE', index_key, ttl_seconds)
redis.call('EXPIRE', data_key, ttl_seconds)
return redis.call('ZCARD', index_key)
"""


# clean stale records
# fetch latest N records
# return JSON strings
LIST_RECORDS_SCRIPT = """
local index_key = KEYS[1]
local data_key = KEYS[2]
local stale_before = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])

local stale_ids = redis.call('ZRANGEBYSCORE', index_key, '-inf', stale_before)
if #stale_ids > 0 then
  redis.call('ZREM', index_key, unpack(stale_ids))
  redis.call('HDEL', data_key, unpack(stale_ids))
end

local record_ids = redis.call('ZREVRANGE', index_key, 0, limit - 1)
if #record_ids == 0 then
  return {}
end

local records = {}
for _, record_id in ipairs(record_ids) do
  local record = redis.call('HGET', data_key, record_id)
  if record then
    table.insert(records, record)
  end
end
return records
"""


class RedisStore:
    """Async Redis persistence for wallet windows, observations, alerts, and live transaction events."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = Redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=settings.redis_socket_timeout_seconds,
            socket_timeout=settings.redis_socket_timeout_seconds,
            health_check_interval=30,
            retry_on_timeout=False,
        )

    # tests redis connection
    async def connect(self) -> None:
        await self.client.ping()

    # closes connection
    async def close(self) -> None:
        await self.client.aclose()

    async def is_healthy(self) -> bool:
        try:
            return bool(
                await asyncio.wait_for(
                    self.client.ping(),
                    timeout=self.settings.redis_healthcheck_timeout_seconds,
                )
            )
        except (RedisError, TimeoutError, asyncio.TimeoutError):
            return False

    async def append_wallet_transactions(
        self,
        wallet: str,
        transactions: list[WalletTransaction],
    ) -> list[WalletTransaction]:
        if not transactions:
            return []

        serialized = [
            transaction.model_dump_json(exclude_none=True)
            for transaction in transactions
        ]
        records = await self.client.eval(
            APPEND_WINDOW_SCRIPT,
            1,
            self._wallet_key(wallet),
            *serialized,
            self.settings.wallet_window_size,
            self.settings.wallet_ttl_seconds,
        )
        return [WalletTransaction.model_validate_json(record) for record in records]

    async def save_alert(self, alert: dict[str, Any]) -> int:
        timestamp = float(alert["timestamp"])
        alert_id = alert.get("alert_id") or self._build_record_id(
            prefix="alert",
            timestamp=timestamp,
            wallet=str(alert.get("wallet", "unknown")),
        )
        alert["alert_id"] = alert_id

        ttl_seconds = self.settings.alert_ttl_seconds
        stale_before = time.time() - ttl_seconds
        serialized = json.dumps(alert, separators=(",", ":"), sort_keys=True)

        return int(
            await self.client.eval(
                SAVE_RECORD_SCRIPT,
                2,
                self._alerts_index_key,
                self._alerts_data_key,
                alert_id,
                serialized,
                timestamp,
                self.settings.max_alerts,
                ttl_seconds,
                stale_before,
            )
        )

    async def list_alerts(self, limit: int) -> list[dict[str, Any]]:
        normalized_limit = self._normalize_limit(limit, self.settings.max_alerts)
        if normalized_limit == 0:
            return []
        
        stale_before = time.time() - self.settings.alert_ttl_seconds
        records = await self.client.eval(
            LIST_RECORDS_SCRIPT,
            2,
            self._alerts_index_key,
            self._alerts_data_key,
            stale_before,
            min(limit, self.settings.max_alerts),
        )
        return [json.loads(record) for record in records]

    async def save_observation(self, record: dict[str, Any]) -> int:
        timestamp = float(record["timestamp"])
        observation_id = record.get("observation_id") or self._build_record_id(
            prefix="obs",
            timestamp=timestamp,
            wallet=str(record.get("wallet", "unknown")),
        )
        record["observation_id"] = observation_id

        ttl_seconds = getattr(
            self.settings,
            "radar_ttl_seconds",
            self.settings.alert_ttl_seconds,
        )
        max_records = getattr(
            self.settings,
            "max_radar_observations",
            max(self.settings.max_alerts, 500),
        )
        stale_before = time.time() - ttl_seconds
        serialized = json.dumps(record, separators=(",", ":"), sort_keys=True)

        return int(
            await self.client.eval(
                SAVE_RECORD_SCRIPT,
                2,
                self._observations_index_key,
                self._observations_data_key,
                observation_id,
                serialized,
                timestamp,
                max_records,
                ttl_seconds,
                stale_before,
            )
        )

    async def list_observations(self, limit: int) -> list[dict[str, Any]]:
        ttl_seconds = getattr(
            self.settings,
            "radar_ttl_seconds",
            self.settings.alert_ttl_seconds,
        )
        max_records = getattr(
            self.settings,
            "max_radar_observations",
            max(self.settings.max_alerts, 500),
        )

        normalized_limit = self._normalize_limit(limit, max_records)
        if normalized_limit == 0:
            return []
        
        stale_before = time.time() - ttl_seconds

        records = await self.client.eval(
            LIST_RECORDS_SCRIPT,
            2,
            self._observations_index_key,
            self._observations_data_key,
            stale_before,
            min(limit, max_records),
        )
        return [json.loads(record) for record in records]

    async def save_transaction_event(
        self,
        transaction: WalletTransaction | SemanticTransactionEvent | dict[str, Any],
    ) -> int:
        """Persist one legacy or semantic transaction event for the live feed."""

        record = self._transaction_event_record(transaction)
        timestamp = float(record["timestamp"])
        record_id = self._transaction_event_id(record)
            
        record["transaction_event_id"] = record_id

        ttl_seconds = getattr(
            self.settings,
            "transaction_event_ttl_seconds",
            3_600,
        )
        max_records = getattr(
            self.settings,
            "max_transaction_events",
            300,
        )
        stale_before = time.time() - ttl_seconds
        serialized = json.dumps(record, separators=(",", ":"), sort_keys=True)

        return int(
            await self.client.eval(
                SAVE_RECORD_SCRIPT,
                2,
                self._transaction_events_index_key,
                self._transaction_events_data_key,
                record_id,
                serialized,
                timestamp,
                max_records,
                ttl_seconds,
                stale_before,
            )
        )

    async def save_transaction_events(
        self,
        transactions: list[
            WalletTransaction | SemanticTransactionEvent | dict[str, Any]
        ],
    ) -> int:
        """Persist multiple transaction events and return how many were attempted."""

        saved = 0
        for transaction in transactions:
            await self.save_transaction_event(transaction)
            saved += 1
        return saved

    async def list_transaction_events(self, limit: int) -> list[dict[str, Any]]:
        ttl_seconds = getattr(
            self.settings,
            "transaction_event_ttl_seconds",
            3_600,
        )
        max_records = getattr(
            self.settings,
            "max_transaction_events",
            300,
        )

        normalized_limit = self._normalize_limit(limit, max_records)
        if normalized_limit == 0:
            return []
    
        stale_before = time.time() - ttl_seconds

        records = await self.client.eval(
            LIST_RECORDS_SCRIPT,
            2,
            self._transaction_events_index_key,
            self._transaction_events_data_key,
            stale_before,
            min(limit, max_records),
        )
        return [json.loads(record) for record in records]

    async def get_wallet_profile(
        self,
        wallet: str,
    ) -> dict[str, Any] | None:
        serialized = await self.client.hget(
            self._wallet_profiles_key,
            wallet,
        )
        if serialized is None:
            return None
        return WalletProfile.model_validate_json(serialized).model_dump()

    async def save_wallet_profile(
        self,
        profile: dict[str, Any],
    ) -> None:
        validated = WalletProfile.model_validate(profile)
        serialized = validated.model_dump_json(exclude_none=False)

        async with self.client.pipeline(transaction=True) as pipeline:
            pipeline.hset(
                self._wallet_profiles_key,
                validated.wallet,
                serialized,
            )
            pipeline.zadd(
                self._wallet_profiles_index_key,
                {validated.wallet: validated.profile_score},
            )
            await pipeline.execute()

    async def list_wallet_profiles(
        self,
        limit: int,
    ) -> list[dict[str, Any]]:
        normalized_limit = self._normalize_limit(limit, 10_000)
        if normalized_limit == 0:
            return []

        wallets = await self.client.zrevrange(
            self._wallet_profiles_index_key,
            0,
            normalized_limit - 1,
        )
        if not wallets:
            return []

        serialized_profiles = await self.client.hmget(
            self._wallet_profiles_key,
            wallets,
        )
        profiles = [
            WalletProfile.model_validate_json(serialized).model_dump()
            for serialized in serialized_profiles
            if serialized is not None
        ]
        profiles.sort(
            key=lambda profile: (
                -float(profile.get("profile_score", 0.0)),
                str(profile.get("wallet", "")),
            )
        )
        return profiles

    async def get_wallet_token_position(
        self,
        wallet: str,
        mint: str,
    ) -> dict[str, Any] | None:
        position_id = self._wallet_token_position_id(wallet, mint)
        serialized = await self.client.hget(
            self._wallet_token_positions_key,
            position_id,
        )
        if serialized is None:
            return None
        return WalletTokenPosition.model_validate_json(serialized).model_dump()

    async def save_wallet_token_position(
        self,
        position: dict[str, Any],
    ) -> None:
        validated = WalletTokenPosition.model_validate(position)
        position_id = self._wallet_token_position_id(
            validated.wallet,
            validated.mint,
        )
        serialized = validated.model_dump_json(exclude_none=False)

        async with self.client.pipeline(transaction=True) as pipeline:
            pipeline.hset(
                self._wallet_token_positions_key,
                position_id,
                serialized,
            )
            pipeline.zadd(
                self._wallet_token_accumulation_index_key,
                {position_id: validated.accumulation_score},
            )
            pipeline.zadd(
                self._wallet_token_distribution_index_key,
                {position_id: validated.distribution_score},
            )
            await pipeline.execute()

    async def list_accumulation_positions(
        self,
        limit: int,
    ) -> list[dict[str, Any]]:
        return await self._list_wallet_token_positions(
            self._wallet_token_accumulation_index_key,
            "accumulation_score",
            limit,
        )

    async def list_distribution_positions(
        self,
        limit: int,
    ) -> list[dict[str, Any]]:
        return await self._list_wallet_token_positions(
            self._wallet_token_distribution_index_key,
            "distribution_score",
            limit,
        )

    async def _list_wallet_token_positions(
        self,
        index_key: str,
        score_field: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        normalized_limit = self._normalize_limit(limit, 10_000)
        if normalized_limit == 0:
            return []

        position_ids = await self.client.zrevrange(
            index_key,
            0,
            normalized_limit - 1,
        )
        if not position_ids:
            return []

        serialized_positions = await self.client.hmget(
            self._wallet_token_positions_key,
            position_ids,
        )
        positions = [
            WalletTokenPosition.model_validate_json(serialized).model_dump()
            for serialized in serialized_positions
            if serialized is not None
        ]
        positions.sort(
            key=lambda position: (
                -float(position.get(score_field, 0.0)),
                str(position.get("wallet", "")),
                str(position.get("mint", "")),
            )
        )
        return positions

    async def save_wallet_edge_summary(
        self,
        summary: dict[str, Any],
    ) -> None:
        validated = WalletEdgeSummary.model_validate(summary)
        serialized = validated.model_dump_json(exclude_none=False)

        async with self.client.pipeline(transaction=True) as pipeline:
            pipeline.hset(
                self._wallet_edge_key,
                validated.wallet,
                serialized,
            )
            pipeline.zadd(
                self._wallet_edge_index_key,
                {validated.wallet: validated.edge_score},
            )
            await pipeline.execute()

    async def list_wallet_edge_summaries(
        self,
        limit: int,
    ) -> list[dict[str, Any]]:
        normalized_limit = self._normalize_limit(limit, 10_000)
        if normalized_limit == 0:
            return []

        wallets = await self.client.zrevrange(
            self._wallet_edge_index_key,
            0,
            normalized_limit - 1,
        )
        if not wallets:
            return []

        serialized_summaries = await self.client.hmget(
            self._wallet_edge_key,
            wallets,
        )
        summaries = [
            WalletEdgeSummary.model_validate_json(serialized).model_dump()
            for serialized in serialized_summaries
            if serialized is not None
        ]
        summaries.sort(
            key=lambda summary: (
                -float(summary.get("edge_score", 0.0)),
                str(summary.get("wallet", "")),
            )
        )
        return summaries

    def _transaction_event_record(
        self,
        transaction: WalletTransaction | SemanticTransactionEvent | dict[str, Any],
    ) -> dict[str, Any]:
        detected_at = datetime.now(timezone.utc).isoformat()

        if isinstance(transaction, SemanticTransactionEvent):
            data = transaction.model_dump()
        elif isinstance(transaction, WalletTransaction):
            data = transaction.model_dump()
        else:
            data = dict(transaction)

        timestamp = int(data["timestamp"])
        transaction_time = datetime.fromtimestamp(
            timestamp,
            tz=timezone.utc,
        ).isoformat()

        if "event_type" in data:
            sol_delta = float(data.get("sol_delta", 0.0))
            token_in = list(data.get("token_in") or [])
            token_out = list(data.get("token_out") or [])

            if (
                (token_in and token_out)
                or (sol_delta < 0 and token_in)
                or (sol_delta > 0 and token_out)
            ):
                direction = "mixed"
            elif sol_delta < 0 or token_out:
                direction = "outgoing"
            elif sol_delta > 0 or token_in:
                direction = "incoming"
            else:
                direction = "unknown"

            record = {
                "wallet": str(data["wallet"]),
                "signature": data.get("signature"),
                "timestamp": timestamp,
                "transaction_time": transaction_time,
                "detected_at": detected_at,
                "event_type": str(data.get("event_type", "unknown")),
                "intent": str(data.get("intent", "unknown")),
                "confidence": float(data.get("confidence", 0.0)),
                "direction": direction,
                "source": str(data.get("source", "helius_semantic_event")),
                "sol_delta": sol_delta,
                "token_in": token_in,
                "token_out": token_out,
                "counterparty": data.get("counterparty"),
                "program_ids": list(data.get("program_ids") or []),
                "labels": list(data.get("labels") or []),
                "destination_category": data.get(
                    "destination_category",
                    "unknown",
                ),
                "program_categories": list(
                    data.get("program_categories") or []
                ),
                "whale_score": (
                    float(data["whale_score"])
                    if data.get("whale_score") is not None
                    else None
                ),
                "intent_score": (
                    float(data["intent_score"])
                    if data.get("intent_score") is not None
                    else None
                ),
                "risk_score": (
                    float(data["risk_score"])
                    if data.get("risk_score") is not None
                    else None
                ),
                "total_score": (
                    float(data["total_score"])
                    if data.get("total_score") is not None
                    else None
                ),
                "score_reasons": list(data.get("score_reasons") or []),
            }
            record["quality_flags"] = list(
                dict.fromkeys(
                    [
                        *list(data.get("quality_flags") or []),
                        *quality_flags_for_transaction_record(record),
                    ]
                )
            )
            return record

        gross_lamports = int(data["gross_amount_lamports"])
        fee_lamports = int(data["fee_lamports"])
        net_lamports = int(data["net_amount_lamports"])

        record = {
            "wallet": str(data["wallet"]),
            "signature": data.get("signature"),
            "timestamp": timestamp,
            "transaction_time": transaction_time,
            "detected_at": detected_at,
            "direction": "outgoing",
            "source": "helius_native_transfer",
            "gross_amount_lamports": gross_lamports,
            "fee_lamports": fee_lamports,
            "net_amount_lamports": net_lamports,
            "gross_amount_sol": gross_lamports / LAMPORTS_PER_SOL,
            "fee_sol": fee_lamports / LAMPORTS_PER_SOL,
            "net_amount_sol": net_lamports / LAMPORTS_PER_SOL,
        }
        record["quality_flags"] = list(
            dict.fromkeys(
                [
                    *list(data.get("quality_flags") or []),
                    *quality_flags_for_transaction_record(record),
                ]
            )
        )
        return record

    def _transaction_event_id(self, record: dict[str, Any]) -> str:
        signature = record.get("signature")
        wallet = str(record.get("wallet", "unknown"))

        if signature and record.get("event_type"):
            return (
                f"tx:{wallet}:{signature}:"
                f"{record['event_type']}:{record.get('intent', 'unknown')}"
            )

        if signature:
            return f"tx:{wallet}:{signature}"

        return record.get("transaction_event_id") or self._build_record_id(
            prefix="tx",
            timestamp=float(record["timestamp"]),
            wallet=wallet,
        )

    def _wallet_key(self, wallet: str) -> str:
        return f"solana:wallet:{wallet}:transactions"

    @staticmethod
    def _wallet_token_position_id(wallet: str, mint: str) -> str:
        return f"{wallet}:{mint}"

    @staticmethod
    def _build_record_id(prefix: str, timestamp: float, wallet: str) -> str:
        return f"{prefix}:{timestamp:.6f}:{wallet}:{uuid.uuid4().hex[:10]}"
    
    @staticmethod
    def _normalize_limit(limit: int, max_limit: int) -> int:
        if limit <= 0:
            return 0
        return min(limit, max_limit)

    @property
    def _observations_index_key(self) -> str:
        return "solana:radar:observations:index"

    @property
    def _observations_data_key(self) -> str:
        return "solana:radar:observations:data"

    @property
    def _alerts_index_key(self) -> str:
        return "solana:alerts:index"

    @property
    def _alerts_data_key(self) -> str:
        return "solana:alerts:data"

    @property
    def _transaction_events_index_key(self) -> str:
        return "solana:transactions:events:index"

    @property
    def _transaction_events_data_key(self) -> str:
        return "solana:transactions:events:data"

    @property
    def _wallet_profiles_key(self) -> str:
        return "solana:wallet:profiles"

    @property
    def _wallet_profiles_index_key(self) -> str:
        return "solana:wallet:profiles:index"

    @property
    def _wallet_token_positions_key(self) -> str:
        return "solana:wallet_token:positions"

    @property
    def _wallet_token_accumulation_index_key(self) -> str:
        return "solana:wallet_token:accumulation:index"

    @property
    def _wallet_token_distribution_index_key(self) -> str:
        return "solana:wallet_token:distribution:index"

    @property
    def _wallet_edge_key(self) -> str:
        return "solana:wallet:edge"

    @property
    def _wallet_edge_index_key(self) -> str:
        return "solana:wallet:edge:index"
