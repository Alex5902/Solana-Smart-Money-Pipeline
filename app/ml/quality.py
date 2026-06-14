"""Deterministic data-quality checks for semantic intelligence records."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from app.ml.events import STABLECOIN_MINTS


SCORE_FIELDS = (
    "whale_score",
    "intent_score",
    "risk_score",
    "total_score",
    "edge_score",
    "profile_score",
    "accumulation_score",
    "distribution_score",
)
ROUTING_CATEGORIES = frozenset({"cex", "dex", "dex_aggregator", "amm"})
ROUTING_LABEL_TERMS = (
    "cex",
    "dex",
    "jupiter",
    "raydium",
    "orca",
    "aggregator",
    "amm",
)
MEANINGFUL_AMOUNT = 1e-12


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump()
    data = getattr(value, "__dict__", None)
    return data if isinstance(data, Mapping) else {}


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def _append(flags: list[str], flag: str) -> None:
    if flag not in flags:
        flags.append(flag)


def _missing_identity_flags(data: Mapping[str, Any]) -> list[str]:
    flags: list[str] = []
    if not str(data.get("wallet") or "").strip():
        flags.append("missing_wallet")

    timestamp = _number(data.get("timestamp"))
    if timestamp is None:
        flags.append("missing_or_invalid_timestamp")
    return flags


def _unit_interval_flag(
    data: Mapping[str, Any],
    field: str,
) -> str | None:
    if field not in data or data.get(field) is None:
        return None
    value = _number(data.get(field))
    if value is None or not 0.0 <= value <= 1.0:
        return f"{field}_outside_0_1"
    return None


def _token_entries(data: Mapping[str, Any], field: str) -> list[Any]:
    value = data.get(field)
    return value if isinstance(value, list) else []


def _meaningful_token_amount(token: Any) -> bool:
    data = _as_mapping(token)
    amount = _number(data.get("amount"))
    return amount is not None and amount > MEANINGFUL_AMOUNT


def _has_stablecoin_flow(
    data: Mapping[str, Any],
    field: str,
) -> bool:
    return any(
        str(_as_mapping(token).get("mint") or "") in STABLECOIN_MINTS
        and _meaningful_token_amount(token)
        for token in _token_entries(data, field)
    )


def _token_quality_flags(
    data: Mapping[str, Any],
    field: str,
) -> list[str]:
    value = data.get(field)
    if value is None:
        return []
    if not isinstance(value, list):
        return [f"{field}_not_a_list"]

    flags: list[str] = []
    for token in value:
        token_data = _as_mapping(token)
        if not token_data:
            _append(flags, f"{field}_entry_invalid")
            continue
        if not str(token_data.get("mint") or "").strip():
            _append(flags, f"{field}_missing_mint")

        amount = _number(token_data.get("amount"))
        if amount is None or amount <= 0.0:
            _append(flags, f"{field}_amount_invalid")

        raw_amount = token_data.get("raw_amount")
        if raw_amount is not None:
            parsed_raw_amount = _number(raw_amount)
            if parsed_raw_amount is None or parsed_raw_amount < 0:
                _append(flags, f"{field}_raw_amount_invalid")

        decimals = token_data.get("decimals")
        if decimals is not None:
            parsed_decimals = _number(decimals)
            if (
                parsed_decimals is None
                or not parsed_decimals.is_integer()
                or not 0 <= parsed_decimals <= 18
            ):
                _append(flags, f"{field}_decimals_invalid")

    return flags


def _routing_claimed_with_unknown_destination(
    data: Mapping[str, Any],
) -> bool:
    destination = str(
        data.get("destination_category") or "unknown"
    ).strip().lower()
    if destination not in {"", "unknown", "none"}:
        return False

    categories = {
        str(category).strip().lower()
        for category in data.get("program_categories") or []
        if category
    }
    if categories & ROUTING_CATEGORIES:
        return True

    labels = " ".join(
        str(label).strip().lower()
        for label in data.get("labels") or []
        if label
    )
    return any(term in labels for term in ROUTING_LABEL_TERMS)


def validate_semantic_event_quality(event: Any) -> list[str]:
    """Return advisory quality flags for one semantic event."""

    data = _as_mapping(event)
    flags = _missing_identity_flags(data)

    confidence_flag = _unit_interval_flag(data, "confidence")
    if confidence_flag:
        _append(flags, confidence_flag)

    if "sol_delta" in data and _number(data.get("sol_delta")) is None:
        _append(flags, "sol_delta_invalid")

    for field in ("token_in", "token_out"):
        for flag in _token_quality_flags(data, field):
            _append(flags, flag)

    intent = str(data.get("intent") or "unknown")
    sol_delta = _number(data.get("sol_delta")) or 0.0
    has_token_in = any(
        _meaningful_token_amount(token)
        for token in _token_entries(data, "token_in")
    )
    has_token_out = any(
        _meaningful_token_amount(token)
        for token in _token_entries(data, "token_out")
    )

    if (
        intent == "probable_buy"
        and not has_token_in
        and sol_delta >= -MEANINGFUL_AMOUNT
        and not _has_stablecoin_flow(data, "token_out")
    ):
        _append(flags, "probable_buy_missing_inflow_or_spend_evidence")

    if (
        intent == "probable_sell"
        and not has_token_out
        and sol_delta <= MEANINGFUL_AMOUNT
        and not _has_stablecoin_flow(data, "token_in")
    ):
        _append(flags, "probable_sell_missing_outflow_or_receive_evidence")

    if _routing_claimed_with_unknown_destination(data):
        _append(flags, "routing_label_with_unknown_destination")

    return flags


def validate_score_quality(score: Any) -> list[str]:
    """Return advisory flags for bounded event or summary scores."""

    data = _as_mapping(score)
    flags = _missing_identity_flags(data)

    for field in ("confidence", *SCORE_FIELDS):
        flag = _unit_interval_flag(data, field)
        if flag:
            _append(flags, flag)

    if (
        data.get("edge_score") is not None
        and _number(data.get("events_with_price")) == 0.0
    ):
        _append(flags, "edge_score_without_priced_events")

    return flags


def validate_alert_quality(alert: dict[str, Any]) -> list[str]:
    """Return advisory flags for rule-based or ML alert dictionaries."""

    data = _as_mapping(alert)
    flags = _missing_identity_flags(data)

    for field in ("confidence", "score"):
        flag = _unit_interval_flag(data, field)
        if flag:
            _append(flags, flag)

    if (
        str(data.get("severity") or "").strip().lower() == "high"
        and not [
            reason
            for reason in data.get("reasons") or []
            if str(reason).strip()
        ]
    ):
        _append(flags, "high_severity_alert_missing_reasons")

    if _routing_claimed_with_unknown_destination(data):
        _append(flags, "routing_label_with_unknown_destination")

    return flags


def quality_flags_for_transaction_record(
    record: dict[str, Any],
) -> list[str]:
    """Validate one live-feed record without rejecting ingestion."""

    data = _as_mapping(record)
    flags: list[str] = []

    if data.get("event_type"):
        for flag in validate_semantic_event_quality(data):
            _append(flags, flag)
    else:
        for flag in _missing_identity_flags(data):
            _append(flags, flag)

    for flag in validate_score_quality(data):
        _append(flags, flag)

    return flags
