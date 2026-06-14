"""Offline historical edge scoring from local token price CSV files.

Expected files live under ``data/token_prices`` and are named ``<mint>.csv``.
Each file must contain ``timestamp`` and ``price`` columns, where timestamps
are Unix seconds and prices are positive floating-point values.
"""

from __future__ import annotations

import csv
import math
from bisect import bisect_left
from pathlib import Path

from pydantic import BaseModel, Field

from app.ml.events import SemanticTransactionEvent


DEFAULT_PRICE_DATA_DIR = Path("data/token_prices")
BUY_INTENTS = frozenset({"probable_buy", "accumulation_candidate"})
SELL_INTENTS = frozenset({"probable_sell", "distribution_candidate"})


class ForwardReturnResult(BaseModel):
    mint: str
    event_timestamp: int
    horizon_seconds: int = Field(ge=1)
    entry_price: float | None
    future_price: float | None
    forward_return: float | None
    available: bool


class WalletEdgeSummary(BaseModel):
    wallet: str
    events_evaluated: int = Field(ge=0)
    events_with_price: int = Field(ge=0)
    buy_events_with_price: int = Field(ge=0)
    sell_events_with_price: int = Field(ge=0)
    avg_buy_forward_return: float | None
    avg_sell_avoided_return: float | None
    buy_win_rate: float | None
    sell_win_rate: float | None
    edge_score: float = Field(ge=0.0, le=1.0)
    edge_reasons: list[str] = Field(default_factory=list)


def _bounded(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(value, 1.0))


def _safe_mint_filename(mint: str) -> str | None:
    normalized = mint.strip()
    if (
        not normalized
        or Path(normalized).name != normalized
        or "/" in normalized
        or "\\" in normalized
    ):
        return None
    return normalized


def load_price_series(
    mint: str,
    data_dir: Path = DEFAULT_PRICE_DATA_DIR,
) -> list[tuple[int, float]]:
    """Load, validate, deduplicate, and sort one local price series."""

    filename = _safe_mint_filename(mint)
    if filename is None:
        return []

    path = data_dir / f"{filename}.csv"
    if not path.is_file():
        return []

    prices_by_timestamp: dict[int, float] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                return []
            fields = {field.strip() for field in reader.fieldnames if field}
            if not {"timestamp", "price"}.issubset(fields):
                return []

            for row in reader:
                try:
                    timestamp_value = float(str(row.get("timestamp", "")).strip())
                    price = float(str(row.get("price", "")).strip())
                except (TypeError, ValueError):
                    continue

                if (
                    not math.isfinite(timestamp_value)
                    or not timestamp_value.is_integer()
                    or timestamp_value <= 0
                    or not math.isfinite(price)
                    or price <= 0
                ):
                    continue

                prices_by_timestamp[int(timestamp_value)] = price
    except (OSError, csv.Error, UnicodeError):
        return []

    return sorted(prices_by_timestamp.items())


def nearest_price_at_or_after(
    series: list[tuple[int, float]],
    timestamp: int,
) -> tuple[int, float] | None:
    """Return the first valid observation at or after the requested time."""

    valid_series = sorted(
        (
            (int(point_timestamp), float(price))
            for point_timestamp, price in series
            if (
                point_timestamp > 0
                and math.isfinite(float(price))
                and float(price) > 0
            )
        ),
        key=lambda point: point[0],
    )
    if not valid_series:
        return None

    timestamps = [point[0] for point in valid_series]
    index = bisect_left(timestamps, timestamp)
    if index >= len(valid_series):
        return None
    return valid_series[index]


def compute_forward_return(
    mint: str,
    event_timestamp: int,
    horizon_seconds: int,
    data_dir: Path = DEFAULT_PRICE_DATA_DIR,
) -> ForwardReturnResult:
    if horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be positive")

    unavailable = ForwardReturnResult(
        mint=mint,
        event_timestamp=event_timestamp,
        horizon_seconds=horizon_seconds,
        entry_price=None,
        future_price=None,
        forward_return=None,
        available=False,
    )
    series = load_price_series(mint, data_dir)
    if not series:
        return unavailable

    entry = nearest_price_at_or_after(series, event_timestamp)
    future = nearest_price_at_or_after(
        series,
        event_timestamp + horizon_seconds,
    )
    if entry is None or future is None:
        return unavailable

    entry_price = entry[1]
    future_price = future[1]
    forward_return = (future_price - entry_price) / entry_price
    if not math.isfinite(forward_return):
        return unavailable

    return ForwardReturnResult(
        mint=mint,
        event_timestamp=event_timestamp,
        horizon_seconds=horizon_seconds,
        entry_price=entry_price,
        future_price=future_price,
        forward_return=forward_return,
        available=True,
    )


def _event_mints(event: SemanticTransactionEvent) -> list[str]:
    if event.intent in BUY_INTENTS:
        return sorted({delta.mint for delta in event.token_in})
    if event.intent in SELL_INTENTS:
        return sorted({delta.mint for delta in event.token_out})
    return []


def summarize_wallet_edge(
    wallet: str,
    events: list[SemanticTransactionEvent],
    horizon_seconds: int = 86_400,
    data_dir: Path = DEFAULT_PRICE_DATA_DIR,
) -> WalletEdgeSummary:
    if horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be positive")

    buy_returns: list[float] = []
    sell_avoided_returns: list[float] = []
    events_evaluated = 0

    for event in events:
        if event.wallet != wallet:
            continue

        for mint in _event_mints(event):
            events_evaluated += 1
            result = compute_forward_return(
                mint=mint,
                event_timestamp=event.timestamp,
                horizon_seconds=horizon_seconds,
                data_dir=data_dir,
            )
            if not result.available or result.forward_return is None:
                continue

            if event.intent in BUY_INTENTS:
                buy_returns.append(result.forward_return)
            elif event.intent in SELL_INTENTS:
                sell_avoided_returns.append(-result.forward_return)

    events_with_price = len(buy_returns) + len(sell_avoided_returns)
    avg_buy_return = (
        sum(buy_returns) / len(buy_returns)
        if buy_returns
        else None
    )
    avg_sell_avoided = (
        sum(sell_avoided_returns) / len(sell_avoided_returns)
        if sell_avoided_returns
        else None
    )
    buy_win_rate = (
        sum(value > 0 for value in buy_returns) / len(buy_returns)
        if buy_returns
        else None
    )
    sell_win_rate = (
        sum(value > 0 for value in sell_avoided_returns)
        / len(sell_avoided_returns)
        if sell_avoided_returns
        else None
    )

    reasons: list[str] = []
    if events_evaluated == 0:
        reasons.append("no_directional_token_events")
    elif events_with_price == 0:
        reasons.append("local_price_data_unavailable")

    directional_returns = [*buy_returns, *sell_avoided_returns]
    edge_score = 0.0
    if directional_returns:
        overall_win_rate = (
            sum(value > 0 for value in directional_returns)
            / len(directional_returns)
        )
        average_directional_return = (
            sum(directional_returns) / len(directional_returns)
        )
        sample_strength = _bounded(
            math.log1p(events_with_price) / math.log1p(20.0)
        )
        win_edge = _bounded((overall_win_rate - 0.5) / 0.5)
        return_strength = _bounded(
            max(average_directional_return, 0.0) / 0.25
        )
        edge_score = _bounded(
            sample_strength
            * (0.60 * win_edge + 0.40 * return_strength)
        )

        if (
            buy_win_rate is not None
            and avg_buy_return is not None
            and buy_win_rate >= 0.60
            and avg_buy_return > 0
        ):
            reasons.append("positive_historical_buy_timing")
        if (
            sell_win_rate is not None
            and avg_sell_avoided is not None
            and sell_win_rate >= 0.60
            and avg_sell_avoided > 0
        ):
            reasons.append("historical_downside_avoidance")
        if events_with_price >= 3:
            reasons.append("repeated_priced_event_evidence")
        if edge_score >= 0.70:
            reasons.append("strong_observed_historical_edge")

    return WalletEdgeSummary(
        wallet=wallet,
        events_evaluated=events_evaluated,
        events_with_price=events_with_price,
        buy_events_with_price=len(buy_returns),
        sell_events_with_price=len(sell_avoided_returns),
        avg_buy_forward_return=avg_buy_return,
        avg_sell_avoided_return=avg_sell_avoided,
        buy_win_rate=buy_win_rate,
        sell_win_rate=sell_win_rate,
        edge_score=edge_score,
        edge_reasons=reasons,
    )
