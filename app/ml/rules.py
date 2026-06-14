"""Explainable deterministic alerts derived from semantic event scores."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, fields
from datetime import datetime, timezone

from pydantic import BaseModel, Field

from app.ml.events import SemanticTransactionEvent
from app.ml.scoring import EventScore


HIGH_TOTAL_SCORE_THRESHOLD = 0.70
HIGH_RISK_SCORE_THRESHOLD = 0.70
HIGH_WHALE_SCORE_THRESHOLD = 0.75
HIGH_INTENT_SCORE_THRESHOLD = 0.80
HIGH_EVENT_CONFIDENCE_THRESHOLD = 0.80


@dataclass(frozen=True)
class RuleThresholds:
    """Immutable rule gates used by production and offline calibration."""

    total_score_threshold: float = HIGH_TOTAL_SCORE_THRESHOLD
    risk_score_threshold: float = HIGH_RISK_SCORE_THRESHOLD
    whale_score_threshold: float = HIGH_WHALE_SCORE_THRESHOLD
    intent_score_threshold: float = HIGH_INTENT_SCORE_THRESHOLD
    event_confidence_threshold: float = HIGH_EVENT_CONFIDENCE_THRESHOLD

    def __post_init__(self) -> None:
        for threshold_field in fields(self):
            value = getattr(self, threshold_field.name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{threshold_field.name} must be between 0.0 and 1.0"
                )


DEFAULT_RULE_THRESHOLDS = RuleThresholds()


class RuleAlert(BaseModel):
    alert_id: str
    wallet: str
    signature: str | None
    timestamp: float
    detected_at: str
    alert_type: str
    severity: str
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    event_type: str
    intent: str
    destination_category: str | None


def _severity(score: float, confidence: float) -> str:
    if score >= 0.85 and confidence >= 0.80:
        return "high"
    if score >= 0.65 or confidence >= 0.75:
        return "medium"
    return "low"


def _alert_id(
    event: SemanticTransactionEvent,
    alert_type: str,
    timestamp: float,
) -> str:
    if event.signature:
        return f"rule:{event.wallet}:{event.signature}:{alert_type}"
    return (
        f"rule:{timestamp:.6f}:{event.wallet}:{alert_type}:"
        f"{uuid.uuid4().hex[:10]}"
    )


def _build_alert(
    event: SemanticTransactionEvent,
    score: EventScore,
    alert_type: str,
    label: str,
    alert_score: float,
    rule_reason: str,
    detected_timestamp: float,
) -> RuleAlert:
    reasons = list(dict.fromkeys([*score.reasons, rule_reason]))
    return RuleAlert(
        alert_id=_alert_id(event, alert_type, detected_timestamp),
        wallet=event.wallet,
        signature=event.signature,
        timestamp=detected_timestamp,
        detected_at=datetime.fromtimestamp(
            detected_timestamp,
            tz=timezone.utc,
        ).isoformat(),
        alert_type=alert_type,
        severity=_severity(score.total_score, event.confidence),
        label=label,
        confidence=event.confidence,
        score=alert_score,
        reasons=reasons,
        event_type=event.event_type,
        intent=event.intent,
        destination_category=event.destination_category,
    )


def _validate_pair(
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
        raise ValueError("Semantic events and scores must align by identity")


def generate_rule_alerts(
    events: list[SemanticTransactionEvent],
    scores: list[EventScore],
    thresholds: RuleThresholds = DEFAULT_RULE_THRESHOLDS,
) -> list[RuleAlert]:
    """Generate explainable alerts without changing model inference."""

    if len(events) != len(scores):
        raise ValueError("Semantic events and scores must have equal lengths")

    generated: list[RuleAlert] = []
    detected_timestamp = time.time()

    for event, score in zip(events, scores, strict=True):
        _validate_pair(event, score)

        if (
            event.intent in {"probable_buy", "accumulation_candidate"}
            and score.total_score >= thresholds.total_score_threshold
        ):
            generated.append(
                _build_alert(
                    event=event,
                    score=score,
                    alert_type="probable_accumulation",
                    label="Probable Accumulation Candidate",
                    alert_score=score.total_score,
                    rule_reason="high_score_accumulation_signal",
                    detected_timestamp=detected_timestamp,
                )
            )

        if (
            event.intent in {"probable_sell", "distribution_candidate"}
            and score.total_score >= thresholds.total_score_threshold
        ):
            generated.append(
                _build_alert(
                    event=event,
                    score=score,
                    alert_type="probable_distribution",
                    label="Probable Distribution Candidate",
                    alert_score=score.total_score,
                    rule_reason="high_score_distribution_signal",
                    detected_timestamp=detected_timestamp,
                )
            )

        if (
            event.destination_category == "CEX-related"
            and score.risk_score >= thresholds.risk_score_threshold
        ):
            generated.append(
                _build_alert(
                    event=event,
                    score=score,
                    alert_type="cex_deposit_risk",
                    label="CEX Deposit Risk",
                    alert_score=score.risk_score,
                    rule_reason="high_risk_cex_destination",
                    detected_timestamp=detected_timestamp,
                )
            )

        if score.whale_score >= thresholds.whale_score_threshold:
            generated.append(
                _build_alert(
                    event=event,
                    score=score,
                    alert_type="large_wallet_activity",
                    label="Large Wallet Activity",
                    alert_score=score.whale_score,
                    rule_reason="high_whale_proxy_score",
                    detected_timestamp=detected_timestamp,
                )
            )

        if (
            event.event_type == "dex_swap"
            and event.confidence >= thresholds.event_confidence_threshold
            and score.intent_score >= thresholds.intent_score_threshold
        ):
            generated.append(
                _build_alert(
                    event=event,
                    score=score,
                    alert_type="dex_swap_high_intent",
                    label="High-Intent DEX Swap",
                    alert_score=score.intent_score,
                    rule_reason="high_confidence_dex_intent",
                    detected_timestamp=detected_timestamp,
                )
            )

    seen: set[tuple[str, str, str]] = set()
    deduped: list[RuleAlert] = []

    for alert in generated:
        if alert.signature is None:
            deduped.append(alert)
            continue

        key = (alert.wallet, alert.signature, alert.alert_type)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(alert)

    return deduped
