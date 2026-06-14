"""Deterministic wallet memory derived from observed semantic events."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from app.ml.events import DEX_DESTINATION_CATEGORIES, SemanticTransactionEvent
from app.ml.scoring import EventScore, score_semantic_event


MAX_TOP_LABELS = 12
MAX_TOP_TOKENS = 20


class WalletProfile(BaseModel):
    wallet: str
    first_seen: int | None
    last_seen: int | None
    event_count: int = Field(default=0, ge=0)
    buy_count: int = Field(default=0, ge=0)
    sell_count: int = Field(default=0, ge=0)
    transfer_count: int = Field(default=0, ge=0)
    dex_event_count: int = Field(default=0, ge=0)
    cex_event_count: int = Field(default=0, ge=0)
    unknown_event_count: int = Field(default=0, ge=0)
    total_abs_sol_delta: float = Field(default=0.0, ge=0.0)
    max_abs_sol_delta: float = Field(default=0.0, ge=0.0)
    avg_whale_score: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_intent_score: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_total_score: float = Field(default=0.0, ge=0.0, le=1.0)
    top_labels: list[str] = Field(default_factory=list)
    top_tokens: list[str] = Field(default_factory=list)
    profile_score: float = Field(default=0.0, ge=0.0, le=1.0)
    profile_reasons: list[str] = Field(default_factory=list)


def _bounded(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(value, 1.0))


def _log_scale(value: float, saturation_value: float) -> float:
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return _bounded(math.log1p(value) / math.log1p(saturation_value))


def _running_average(
    current_average: float,
    previous_count: int,
    new_value: float,
) -> float:
    average = (
        current_average * previous_count + _bounded(new_value)
    ) / (previous_count + 1)
    return _bounded(average)


def _rank_observed(
    existing: list[str],
    observed: list[str],
    limit: int,
) -> list[str]:
    """Keep a deterministic, bounded most-recently-observed ranking."""

    ranked: list[str] = []
    for value in [*sorted(set(observed)), *existing]:
        normalized = str(value).strip()
        if normalized and normalized not in ranked:
            ranked.append(normalized)
    return ranked[:limit]


def _is_dex_event(event: SemanticTransactionEvent) -> bool:
    return (
        event.event_type == "dex_swap"
        or event.destination_category == "DEX-related"
        or bool(set(event.program_categories) & DEX_DESTINATION_CATEGORIES)
    )


def _profile_score(profile: WalletProfile) -> tuple[float, list[str]]:
    event_count = max(profile.event_count, 1)
    repeated_activity = _log_scale(profile.event_count, 20.0)
    repeated_high_score = profile.avg_total_score * repeated_activity
    max_sol_activity = _log_scale(profile.max_abs_sol_delta, 1_000.0)
    dex_frequency = _bounded(profile.dex_event_count / 5.0)
    cex_frequency = _bounded(profile.cex_event_count / 3.0)

    directional_count = profile.buy_count + profile.sell_count
    directional_frequency = _bounded(directional_count / 5.0)
    directional_clarity = directional_count / event_count
    clear_behavior = directional_frequency * (
        0.5 + 0.5 * directional_clarity
    )

    # This profile score combines repeated scored activity and observable
    # routing/size patterns. It does not estimate holdings or wallet value.
    profile_score = _bounded(
        0.40 * repeated_high_score
        + 0.25 * max_sol_activity
        + 0.15 * dex_frequency
        + 0.10 * cex_frequency
        + 0.10 * clear_behavior
    )

    reasons: list[str] = []
    if profile.event_count >= 3 and profile.avg_total_score >= 0.60:
        reasons.append("repeated_high_score_events")
    if profile.max_abs_sol_delta >= 100.0:
        reasons.append("large_observed_sol_movement")
    elif profile.max_abs_sol_delta >= 10.0:
        reasons.append("notable_observed_sol_movement")
    if profile.dex_event_count >= 3:
        reasons.append("frequent_dex_activity")
    if profile.cex_event_count >= 2:
        reasons.append("frequent_cex_activity")
    if directional_count >= 3 and directional_clarity >= 0.50:
        reasons.append("clear_buy_sell_behavior")

    return profile_score, reasons


def _validate_event_score(
    event: SemanticTransactionEvent,
    score: EventScore,
) -> None:
    event_identity = (
        event.wallet,
        event.signature,
        event.timestamp,
        event.event_type,
        event.intent,
    )
    score_identity = (
        score.wallet,
        score.signature,
        score.timestamp,
        score.event_type,
        score.intent,
    )
    if event_identity != score_identity:
        raise ValueError("Semantic event and score must align by identity")


def update_wallet_profile(
    profile: WalletProfile | None,
    event: SemanticTransactionEvent,
    score: EventScore | None,
) -> WalletProfile:
    """Apply one observed event to a wallet profile."""

    if profile is not None and profile.wallet != event.wallet:
        raise ValueError("Wallet profile and semantic event must share a wallet")

    effective_score = score or score_semantic_event(event)
    _validate_event_score(event, effective_score)

    updated = (
        profile.model_copy(deep=True)
        if profile is not None
        else WalletProfile(
            wallet=event.wallet,
            first_seen=None,
            last_seen=None,
        )
    )
    previous_count = updated.event_count
    updated.event_count += 1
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

    if event.intent in {"probable_buy", "accumulation_candidate"}:
        updated.buy_count += 1
    if event.intent in {"probable_sell", "distribution_candidate"}:
        updated.sell_count += 1
    if event.intent == "transfer":
        updated.transfer_count += 1
    if _is_dex_event(event):
        updated.dex_event_count += 1
    if event.destination_category == "CEX-related":
        updated.cex_event_count += 1
    if (
        event.intent == "unknown"
        or event.event_type in {"unknown", "balance_change"}
    ):
        updated.unknown_event_count += 1

    absolute_sol_delta = (
        abs(event.sol_delta)
        if math.isfinite(event.sol_delta)
        else 0.0
    )
    updated.total_abs_sol_delta += absolute_sol_delta
    updated.max_abs_sol_delta = max(
        updated.max_abs_sol_delta,
        absolute_sol_delta,
    )
    updated.avg_whale_score = _running_average(
        updated.avg_whale_score,
        previous_count,
        effective_score.whale_score,
    )
    updated.avg_intent_score = _running_average(
        updated.avg_intent_score,
        previous_count,
        effective_score.intent_score,
    )
    updated.avg_risk_score = _running_average(
        updated.avg_risk_score,
        previous_count,
        effective_score.risk_score,
    )
    updated.avg_total_score = _running_average(
        updated.avg_total_score,
        previous_count,
        effective_score.total_score,
    )

    token_mints = [
        token.mint
        for token in [*event.token_in, *event.token_out]
    ]
    updated.top_labels = _rank_observed(
        updated.top_labels,
        event.labels,
        MAX_TOP_LABELS,
    )
    updated.top_tokens = _rank_observed(
        updated.top_tokens,
        token_mints,
        MAX_TOP_TOKENS,
    )
    updated.profile_score, updated.profile_reasons = _profile_score(updated)

    return WalletProfile.model_validate(updated.model_dump())


def update_wallet_profiles(
    events: list[SemanticTransactionEvent],
    scores: list[EventScore],
) -> list[WalletProfile]:
    """Build one deterministic in-memory profile per wallet for a batch."""

    if len(events) != len(scores):
        raise ValueError("Semantic events and scores must have equal lengths")

    profiles: dict[str, WalletProfile] = {}
    for event, score in zip(events, scores, strict=True):
        profiles[event.wallet] = update_wallet_profile(
            profiles.get(event.wallet),
            event,
            score,
        )

    return list(profiles.values())
