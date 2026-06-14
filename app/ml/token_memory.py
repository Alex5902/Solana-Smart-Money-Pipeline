"""Deterministic wallet-token accumulation and distribution memory."""

from __future__ import annotations

import math
from collections import defaultdict

from pydantic import BaseModel, Field

from app.ml.events import SemanticTransactionEvent, TokenDelta


BUY_INTENTS = frozenset({"probable_buy", "accumulation_candidate"})
SELL_INTENTS = frozenset({"probable_sell", "distribution_candidate"})


class WalletTokenPosition(BaseModel):
    wallet: str
    mint: str
    symbol: str | None = None
    first_seen: int | None
    last_seen: int | None
    buy_events: int = Field(default=0, ge=0)
    sell_events: int = Field(default=0, ge=0)
    token_in_amount: float = Field(default=0.0, ge=0.0)
    token_out_amount: float = Field(default=0.0, ge=0.0)
    net_token_amount: float = 0.0
    sol_spent_estimate: float = Field(default=0.0, ge=0.0)
    sol_received_estimate: float = Field(default=0.0, ge=0.0)
    net_sol_flow: float = 0.0
    accumulation_score: float = Field(default=0.0, ge=0.0, le=1.0)
    distribution_score: float = Field(default=0.0, ge=0.0, le=1.0)
    position_reasons: list[str] = Field(default_factory=list)


def _bounded(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(value, 1.0))


def _log_scale(value: float, saturation_value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return _bounded(math.log1p(value) / math.log1p(saturation_value))


def _safe_amount(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, value)


def _aggregate_deltas(
    deltas: list[TokenDelta],
) -> dict[str, tuple[float, str | None]]:
    amounts: defaultdict[str, float] = defaultdict(float)
    symbols: dict[str, str] = {}

    for delta in deltas:
        amount = _safe_amount(delta.amount)
        if amount <= 0:
            continue
        amounts[delta.mint] += amount
        if delta.symbol and delta.mint not in symbols:
            symbols[delta.mint] = delta.symbol

    return {
        mint: (amount, symbols.get(mint))
        for mint, amount in sorted(amounts.items())
    }


def _relevant_deltas(
    event: SemanticTransactionEvent,
) -> dict[str, tuple[float, str | None]]:
    if event.intent in BUY_INTENTS:
        return _aggregate_deltas(event.token_in)
    if event.intent in SELL_INTENTS:
        return _aggregate_deltas(event.token_out)
    return {}


def _position_scores(
    position: WalletTokenPosition,
) -> tuple[float, float, list[str]]:
    positive_net = max(position.net_token_amount, 0.0)

    accumulation_score = _bounded(
        0.45 * _log_scale(position.buy_events, 10.0)
        + 0.30 * _log_scale(positive_net, 1_000_000.0)
        + 0.25 * _log_scale(position.sol_spent_estimate, 1_000.0)
    )
    distribution_score = _bounded(
        0.45 * _log_scale(position.sell_events, 10.0)
        + 0.30 * _log_scale(position.token_out_amount, 1_000_000.0)
        + 0.25 * _log_scale(position.sol_received_estimate, 1_000.0)
    )

    reasons: list[str] = []
    if position.buy_events >= 3:
        reasons.append("repeated_token_accumulation")
    if positive_net > 0:
        reasons.append("positive_observed_token_balance")
    if position.sol_spent_estimate >= 100.0:
        reasons.append("high_observed_sol_spend")
    elif position.sol_spent_estimate >= 10.0:
        reasons.append("notable_observed_sol_spend")
    if position.sell_events >= 3:
        reasons.append("repeated_token_distribution")
    if position.token_out_amount > 0:
        reasons.append("observed_token_outflow")
    if position.sol_received_estimate >= 100.0:
        reasons.append("high_observed_sol_receipts")
    elif position.sol_received_estimate >= 10.0:
        reasons.append("notable_observed_sol_receipts")

    return accumulation_score, distribution_score, reasons


def update_wallet_token_position(
    position: WalletTokenPosition | None,
    event: SemanticTransactionEvent,
) -> WalletTokenPosition:
    """Apply one directional semantic event to one wallet-token position."""

    relevant = _relevant_deltas(event)
    if not relevant:
        raise ValueError(
            "Semantic event has no token movement for position memory"
        )

    if position is None:
        if len(relevant) != 1:
            raise ValueError(
                "A mint is required when an event contains multiple token movements"
            )
        mint = next(iter(relevant))
        position = WalletTokenPosition(
            wallet=event.wallet,
            mint=mint,
            first_seen=None,
            last_seen=None,
        )

    if position.wallet != event.wallet:
        raise ValueError("Position and semantic event must share a wallet")
    if position.mint not in relevant:
        raise ValueError("Semantic event does not update the position mint")

    amount, symbol = relevant[position.mint]
    updated = position.model_copy(deep=True)
    updated.symbol = updated.symbol or symbol
    updated.first_seen = (
        event.timestamp
        if updated.first_seen is None
        else min(updated.first_seen, event.timestamp)
    )
    updated.last_seen = (
        event.timestamp
        if updated.last_seen is None
        else max(updated.last_seen, event.timestamp)
    )

    # A Helius event can contain multiple target mints without exposing a
    # defensible SOL allocation per mint. Split observed SOL flow evenly.
    sol_share = (
        abs(event.sol_delta) / len(relevant)
        if math.isfinite(event.sol_delta)
        else 0.0
    )

    if event.intent in BUY_INTENTS:
        updated.buy_events += 1
        updated.token_in_amount += amount
        if event.sol_delta < 0:
            updated.sol_spent_estimate += sol_share

    if event.intent in SELL_INTENTS:
        updated.sell_events += 1
        updated.token_out_amount += amount
        if event.sol_delta > 0:
            updated.sol_received_estimate += sol_share

    updated.net_token_amount = (
        updated.token_in_amount - updated.token_out_amount
    )
    updated.net_sol_flow = (
        updated.sol_received_estimate - updated.sol_spent_estimate
    )
    (
        updated.accumulation_score,
        updated.distribution_score,
        updated.position_reasons,
    ) = _position_scores(updated)

    return WalletTokenPosition.model_validate(updated.model_dump())


def extract_wallet_token_updates(
    events: list[SemanticTransactionEvent],
) -> list[WalletTokenPosition]:
    """Aggregate directional token memory updates by wallet and mint."""

    positions: dict[tuple[str, str], WalletTokenPosition] = {}

    for event in events:
        for mint, (_, symbol) in _relevant_deltas(event).items():
            key = (event.wallet, mint)
            current = positions.get(key)
            if current is None:
                current = WalletTokenPosition(
                    wallet=event.wallet,
                    mint=mint,
                    symbol=symbol,
                    first_seen=None,
                    last_seen=None,
                )
            positions[key] = update_wallet_token_position(current, event)

    return [
        positions[key]
        for key in sorted(positions)
    ]
