"""Deterministic event-level scoring for semantic Solana activity."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from app.ml.events import SemanticTransactionEvent


class EventScore(BaseModel):
    wallet: str
    signature: str | None
    timestamp: int
    event_type: str
    intent: str
    confidence: float = Field(ge=0.0, le=1.0)
    whale_score: float = Field(ge=0.0, le=1.0)
    intent_score: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=1.0)
    total_score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


def _bounded(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(value, 1.0))


def _log_scale(value: float, saturation_value: float) -> float:
    """Map a non-negative observable to 0..1 with diminishing returns."""

    if not math.isfinite(value) or value <= 0:
        return 0.0
    return _bounded(
        math.log1p(value) / math.log1p(saturation_value)
    )


def _token_movement(event: SemanticTransactionEvent) -> float:
    amounts = (
        delta.amount
        for delta in event.token_in + event.token_out
    )
    return sum(
        abs(amount)
        for amount in amounts
        if math.isfinite(amount)
    )


def _whale_score(
    event: SemanticTransactionEvent,
    reasons: list[str],
) -> float:
    absolute_sol = abs(event.sol_delta) if math.isfinite(event.sol_delta) else 0.0
    token_amount = _token_movement(event)

    # 1,000 SOL and 1,000,000 visible token units saturate their respective
    # event-level size proxies. Token units are not treated as market value.
    sol_component = _log_scale(absolute_sol, 1_000.0)
    token_component = _log_scale(token_amount, 1_000_000.0)

    # SOL is the stronger comparable proxy. Token movement can independently
    # lift the score, but cannot fully imply whale size without price data.
    whale_score = 1.0 - (
        (1.0 - sol_component) * (1.0 - 0.65 * token_component)
    )

    if absolute_sol >= 100:
        reasons.append("large_sol_movement")
    elif absolute_sol >= 10:
        reasons.append("notable_sol_movement")

    if token_amount >= 100_000:
        reasons.append("large_token_movement")
    elif token_amount >= 1_000:
        reasons.append("notable_token_movement")

    return _bounded(whale_score)


def _intent_score(
    event: SemanticTransactionEvent,
    reasons: list[str],
) -> float:
    intent_strength = {
        "probable_buy": 0.90,
        "probable_sell": 0.90,
        "accumulation_candidate": 0.75,
        "distribution_candidate": 0.75,
        "transfer": 0.35,
        "unknown": 0.10,
    }.get(event.intent, 0.10)
    event_strength = {
        "dex_swap": 0.90,
        "token_transfer": 0.45,
        "native_transfer": 0.45,
        "balance_change": 0.15,
        "unknown": 0.10,
    }.get(event.event_type, 0.10)

    confidence = _bounded(event.confidence)
    score = (
        0.65 * intent_strength
        + 0.20 * event_strength
        + 0.15 * confidence
    )

    if event.intent == "probable_buy":
        reasons.append("probable_buy_intent")
    elif event.intent == "probable_sell":
        reasons.append("probable_sell_intent")
    elif event.intent == "accumulation_candidate":
        reasons.append("accumulation_candidate")
    elif event.intent == "distribution_candidate":
        reasons.append("distribution_candidate")

    if event.event_type == "dex_swap":
        reasons.append("dex_swap_pattern")
    if confidence >= 0.80:
        reasons.append("high_event_confidence")

    return _bounded(score)


def _risk_score(
    event: SemanticTransactionEvent,
    reasons: list[str],
) -> float:
    risk = 0.0

    if event.intent == "probable_sell":
        risk += 0.55
        reasons.append("probable_sell_pressure")
    elif event.intent == "distribution_candidate":
        risk += 0.45
        reasons.append("distribution_pressure")

    if event.destination_category == "CEX-related":
        risk += 0.35
        reasons.append("cex_related_destination")

    # Unknown destinations contribute no risk. Buy and accumulation signals
    # strengthen intent but are deliberately not treated as sell pressure.
    confidence_factor = 0.75 + 0.25 * _bounded(event.confidence)
    return _bounded(risk * confidence_factor)


def score_semantic_event(event: SemanticTransactionEvent) -> EventScore:
    reasons: list[str] = []
    whale_score = _whale_score(event, reasons)
    intent_score = _intent_score(event, reasons)
    risk_score = _risk_score(event, reasons)

    # Total score balances observable size and intent, with risk as a smaller
    # contributor. It is event-level only and contains no historical signal.
    total_score = _bounded(
        0.45 * whale_score
        + 0.40 * intent_score
        + 0.15 * risk_score
    )

    return EventScore(
        wallet=event.wallet,
        signature=event.signature,
        timestamp=event.timestamp,
        event_type=event.event_type,
        intent=event.intent,
        confidence=_bounded(event.confidence),
        whale_score=whale_score,
        intent_score=intent_score,
        risk_score=risk_score,
        total_score=total_score,
        reasons=reasons,
    )


def score_semantic_events(
    events: list[SemanticTransactionEvent],
) -> list[EventScore]:
    return [score_semantic_event(event) for event in events]
