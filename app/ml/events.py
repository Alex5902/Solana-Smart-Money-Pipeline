"""Deterministic semantic extraction for Helius enhanced transactions.

This module is intentionally separate from ``features.py``. The Isolation
Forest pipeline continues to consume only explicit outgoing native SOL
transfers, while this parser produces token-aware semantic events.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Literal

import base58
from pydantic import BaseModel, Field, field_validator

from app.core.labels import AddressLabel, AddressLabelStore, load_default_label_store


LAMPORTS_PER_SOL = 1_000_000_000
USDC_MINT = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
USDT_MINT = "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB"
STABLECOIN_MINTS = frozenset({USDC_MINT, USDT_MINT})
DEX_DESTINATION_CATEGORIES = frozenset({"dex", "dex_aggregator", "amm"})

EventType = Literal[
    "native_transfer",
    "token_transfer",
    "dex_swap",
    "balance_change",
    "unknown",
]
EventIntent = Literal[
    "probable_buy",
    "probable_sell",
    "transfer",
    "accumulation_candidate",
    "distribution_candidate",
    "unknown",
]


class SemanticPayloadValidationError(ValueError):
    """Raised when the webhook envelope cannot be parsed safely."""


class TokenDelta(BaseModel):
    mint: str
    amount: float
    raw_amount: int | None = None
    decimals: int | None = None
    symbol: str | None = None

    @field_validator("mint")
    @classmethod
    def validate_mint(cls, value: str) -> str:
        return _validate_solana_address(value, "mint")


class SemanticTransactionEvent(BaseModel):
    wallet: str
    signature: str | None
    timestamp: int
    event_type: EventType
    intent: EventIntent
    confidence: float = Field(ge=0.0, le=1.0)
    sol_delta: float
    token_in: list[TokenDelta] = Field(default_factory=list)
    token_out: list[TokenDelta] = Field(default_factory=list)
    counterparty: str | None
    program_ids: list[str] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    destination_category: str | None = "unknown"
    program_categories: list[str] = Field(default_factory=list)
    source: str = "helius_semantic_event"

    @field_validator("wallet")
    @classmethod
    def validate_wallet(cls, value: str) -> str:
        return _validate_solana_address(value, "wallet")

    @field_validator("counterparty")
    @classmethod
    def validate_counterparty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_solana_address(value, "counterparty")


@dataclass(frozen=True)
class _ParsedTokenAmount:
    amount: Decimal
    raw_amount: int | None
    decimals: int | None


@dataclass
class _TokenAggregate:
    amount: Decimal = Decimal(0)
    raw_amount: int | None = 0
    decimals: int | None = None
    symbol: str | None = None
    _has_decimals: bool = False
    _mixed_decimals: bool = False

    def add(
        self,
        parsed: _ParsedTokenAmount,
        multiplier: int,
        symbol: str | None,
    ) -> None:
        self.amount += parsed.amount * multiplier

        if parsed.raw_amount is None:
            self.raw_amount = None
        elif self.raw_amount is not None:
            self.raw_amount += parsed.raw_amount * multiplier

        if parsed.decimals is not None:
            if not self._has_decimals:
                self.decimals = parsed.decimals
                self._has_decimals = True
            elif self.decimals != parsed.decimals:
                self.decimals = None
                self.raw_amount = None
                self._mixed_decimals = True

        if self._mixed_decimals:
            self.decimals = None

        if self.symbol is None and symbol:
            self.symbol = symbol

    def to_delta(self, mint: str) -> TokenDelta:
        return TokenDelta(
            mint=mint,
            amount=abs(float(self.amount)),
            raw_amount=(
                abs(self.raw_amount)
                if self.raw_amount is not None
                else None
            ),
            decimals=self.decimals,
            symbol=self.symbol,
        )


@dataclass(frozen=True)
class _TokenMovement:
    wallet: str
    mint: str
    parsed: _ParsedTokenAmount
    symbol: str | None
    token_account: str | None


def _validate_solana_address(value: Any, field_name: str = "wallet") -> str:
    if not isinstance(value, str):
        raise SemanticPayloadValidationError(f"{field_name} must be a string")

    address = value.strip()
    if not address:
        raise SemanticPayloadValidationError(
            f"{field_name} must be a non-empty Solana address"
        )

    try:
        decoded = base58.b58decode(address)
    except ValueError:
        raise SemanticPayloadValidationError(
            f"{field_name} must be a valid base58 Solana address"
        ) from None

    if len(decoded) != 32:
        raise SemanticPayloadValidationError(
            f"{field_name} must decode to 32 bytes"
        )

    return address


def _safe_address(value: Any) -> str | None:
    try:
        return _validate_solana_address(value)
    except SemanticPayloadValidationError:
        return None


def _safe_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None

    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None

    return parsed if parsed.is_finite() else None


def _safe_integer(value: Any) -> int | None:
    parsed = _safe_decimal(value)
    if parsed is None or parsed != parsed.to_integral_value():
        return None
    return int(parsed)


def _safe_timestamp(value: Any) -> int | None:
    timestamp = _safe_integer(value)
    return timestamp if timestamp is not None and timestamp > 0 else None


def _safe_nonnegative_integer(value: Any) -> int | None:
    parsed = _safe_integer(value)
    return parsed if parsed is not None and parsed >= 0 else None


def _safe_decimals(value: Any) -> int | None:
    parsed = _safe_nonnegative_integer(value)
    return parsed if parsed is not None and parsed <= 255 else None


def _token_symbol(record: dict[str, Any]) -> str | None:
    symbol = record.get("symbol")
    if not symbol and isinstance(record.get("tokenMetadata"), dict):
        symbol = record["tokenMetadata"].get("symbol")
    if not symbol and isinstance(record.get("token"), dict):
        symbol = record["token"].get("symbol")
    return str(symbol).strip() if symbol else None


def _parse_token_amount(record: dict[str, Any]) -> _ParsedTokenAmount | None:
    raw_container = record.get("rawTokenAmount")
    raw_value: Any = None
    decimals_value: Any = record.get("decimals")

    if isinstance(raw_container, dict):
        raw_value = (
            raw_container.get("tokenAmount")
            if raw_container.get("tokenAmount") is not None
            else raw_container.get("amount")
        )
        decimals_value = raw_container.get("decimals", decimals_value)
    elif raw_container is not None:
        raw_value = raw_container

    if raw_value is None:
        raw_value = record.get("rawAmount")

    raw_amount = _safe_integer(raw_value)
    decimals = _safe_decimals(decimals_value)

    if raw_amount is not None and decimals is not None:
        return _ParsedTokenAmount(
            amount=Decimal(raw_amount) / (Decimal(10) ** decimals),
            raw_amount=raw_amount,
            decimals=decimals,
        )

    ui_value: Any = record.get("tokenAmount")
    if ui_value is None:
        ui_value = record.get("amount")

    ui_container = record.get("uiTokenAmount")
    if ui_value is None and isinstance(ui_container, dict):
        ui_value = (
            ui_container.get("uiAmountString")
            if ui_container.get("uiAmountString") is not None
            else ui_container.get("uiAmount")
        )
    elif ui_value is None and ui_container is not None:
        ui_value = ui_container

    amount = _safe_decimal(ui_value)
    if amount is None:
        return None

    return _ParsedTokenAmount(
        amount=amount,
        raw_amount=raw_amount,
        decimals=decimals,
    )


def _absolute_token_amount(
    parsed: _ParsedTokenAmount,
) -> _ParsedTokenAmount:
    return _ParsedTokenAmount(
        amount=abs(parsed.amount),
        raw_amount=abs(parsed.raw_amount) if parsed.raw_amount is not None else None,
        decimals=parsed.decimals,
    )


def _extract_program_ids(transaction: dict[str, Any]) -> list[str]:
    program_ids: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                normalized_key = key.replace("_", "").lower()

                if normalized_key in {"programid", "programaccount"}:
                    address = _safe_address(child)
                    if address:
                        program_ids.add(address)
                elif normalized_key == "programids" and isinstance(child, list):
                    for candidate in child:
                        address = _safe_address(candidate)
                        if address:
                            program_ids.add(address)

                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(transaction)
    return sorted(program_ids)


def _add_token_change(
    changes: dict[str, dict[str, _TokenAggregate]],
    wallet: str,
    mint: str,
    parsed: _ParsedTokenAmount,
    multiplier: int,
    symbol: str | None,
) -> None:
    aggregate = changes[wallet].setdefault(mint, _TokenAggregate())
    aggregate.add(parsed, multiplier, symbol)


def _iter_balance_change_records(
    transaction: dict[str, Any],
) -> Iterable[tuple[dict[str, Any], str | None]]:
    top_level_changes = transaction.get("tokenBalanceChanges")
    if isinstance(top_level_changes, list):
        for change in top_level_changes:
            if isinstance(change, dict):
                yield change, None

    account_data = transaction.get("accountData")
    if not isinstance(account_data, list):
        return

    for account_record in account_data:
        if not isinstance(account_record, dict):
            continue

        parent_account = _safe_address(account_record.get("account"))
        nested_changes = account_record.get("tokenBalanceChanges")
        if not isinstance(nested_changes, list):
            continue

        for change in nested_changes:
            if isinstance(change, dict):
                yield change, parent_account


def _build_token_deltas(
    mint_changes: dict[str, _TokenAggregate],
) -> tuple[list[TokenDelta], list[TokenDelta]]:
    token_in: list[TokenDelta] = []
    token_out: list[TokenDelta] = []

    for mint in sorted(mint_changes):
        aggregate = mint_changes[mint]
        if aggregate.amount == 0:
            continue

        delta = aggregate.to_delta(mint)
        if aggregate.amount > 0:
            token_in.append(delta)
        else:
            token_out.append(delta)

    return token_in, token_out


def _classify_event(
    token_in: list[TokenDelta],
    token_out: list[TokenDelta],
    explicit_sol_delta: Decimal,
    has_native_transfer: bool,
    has_balance_change: bool,
) -> tuple[EventType, EventIntent, float]:
    in_mints = {delta.mint for delta in token_in}
    out_mints = {delta.mint for delta in token_out}
    nonstable_in = bool(in_mints - STABLECOIN_MINTS)
    nonstable_out = bool(out_mints - STABLECOIN_MINTS)
    stable_in = bool(in_mints & STABLECOIN_MINTS)
    stable_out = bool(out_mints & STABLECOIN_MINTS)

    probable_buy = nonstable_in and (
        stable_out or explicit_sol_delta < 0
    )
    probable_sell = nonstable_out and (
        stable_in or explicit_sol_delta > 0
    )
    is_swap = bool(token_in and token_out) or probable_buy or probable_sell

    if is_swap:
        if probable_buy and not probable_sell:
            intent: EventIntent = "probable_buy"
        elif probable_sell and not probable_buy:
            intent = "probable_sell"
        else:
            intent = "unknown"
        return "dex_swap", intent, 0.85

    if token_in or token_out:
        return "token_transfer", "transfer", 0.65

    if has_native_transfer:
        return "native_transfer", "transfer", 0.65

    if has_balance_change:
        return "balance_change", "unknown", 0.35

    return "unknown", "unknown", 0.35


def _dedupe_events(
    events: list[SemanticTransactionEvent],
) -> list[SemanticTransactionEvent]:
    seen: set[tuple[Any, ...]] = set()
    deduped: list[SemanticTransactionEvent] = []

    for event in events:
        key = (
            event.wallet,
            event.signature,
            event.event_type,
            event.intent,
            round(event.sol_delta, 12),
            tuple(delta.mint for delta in event.token_in),
            tuple(delta.mint for delta in event.token_out),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(event)

    return deduped


def _destination_category(
    counterparty_label: AddressLabel | None,
    program_labels: list[AddressLabel],
) -> str:
    categories = {
        label.category
        for label in program_labels
    }
    if counterparty_label is not None:
        categories.add(counterparty_label.category)

    if "cex" in categories:
        return "CEX-related"
    if categories & DEX_DESTINATION_CATEGORIES:
        return "DEX-related"
    return "unknown"


def _enrich_address_labels(
    labels: set[str],
    counterparty: str | None,
    program_ids: list[str],
    label_store: AddressLabelStore,
) -> tuple[list[str], str, list[str]]:
    program_labels = label_store.labels_for(program_ids)
    counterparty_label = (
        label_store.get(counterparty)
        if counterparty is not None
        else None
    )

    for address_label in program_labels:
        labels.add(address_label.label)
    if counterparty_label is not None:
        labels.add(counterparty_label.label)

    program_categories = sorted(
        {address_label.category for address_label in program_labels}
    )
    destination_category = _destination_category(
        counterparty_label,
        program_labels,
    )

    return sorted(labels), destination_category, program_categories


def extract_semantic_events(
    payload: Any,
    label_store: AddressLabelStore | None = None,
) -> list[SemanticTransactionEvent]:
    """Extract deterministic wallet-level semantic events from Helius payloads."""

    if not isinstance(payload, list) or not payload:
        raise SemanticPayloadValidationError(
            "Webhook body must be a non-empty transaction list"
        )

    label_store = label_store or load_default_label_store()
    events: list[SemanticTransactionEvent] = []

    for transaction_index, transaction in enumerate(payload):
        if not isinstance(transaction, dict):
            raise SemanticPayloadValidationError(
                f"Transaction at index {transaction_index} must be an object"
            )

        timestamp = _safe_timestamp(transaction.get("timestamp"))
        if timestamp is None:
            continue

        signature_value = transaction.get("signature")
        signature = (
            str(signature_value).strip()
            if signature_value is not None and str(signature_value).strip()
            else None
        )
        program_ids = _extract_program_ids(transaction)

        explicit_sol_lamports: defaultdict[str, int] = defaultdict(int)
        fallback_sol_lamports: defaultdict[str, int] = defaultdict(int)
        counterparties: defaultdict[str, set[str]] = defaultdict(set)
        labels_by_wallet: defaultdict[str, set[str]] = defaultdict(set)
        token_changes: defaultdict[str, dict[str, _TokenAggregate]] = defaultdict(dict)
        explicit_token_pairs: set[tuple[str, str]] = set()

        native_transfers = transaction.get("nativeTransfers")
        if isinstance(native_transfers, list):
            for transfer in native_transfers:
                if not isinstance(transfer, dict):
                    continue

                sender = _safe_address(
                    transfer.get("fromUserAccount") or transfer.get("fromUser")
                )
                recipient = _safe_address(
                    transfer.get("toUserAccount") or transfer.get("toUser")
                )
                lamports = _safe_nonnegative_integer(transfer.get("amount"))
                if lamports is None or lamports == 0:
                    continue

                if sender:
                    explicit_sol_lamports[sender] -= lamports
                    labels_by_wallet[sender].add("explicit_native_transfer")
                    if recipient and recipient != sender:
                        counterparties[sender].add(recipient)

                if recipient:
                    explicit_sol_lamports[recipient] += lamports
                    labels_by_wallet[recipient].add("explicit_native_transfer")
                    if sender and sender != recipient:
                        counterparties[recipient].add(sender)

        token_transfers = transaction.get("tokenTransfers")
        if isinstance(token_transfers, list):
            for transfer in token_transfers:
                if not isinstance(transfer, dict):
                    continue

                mint = _safe_address(transfer.get("mint"))
                parsed = _parse_token_amount(transfer)
                if mint is None or parsed is None or parsed.amount == 0:
                    continue

                parsed = _absolute_token_amount(parsed)
                symbol = _token_symbol(transfer)
                sender = _safe_address(
                    transfer.get("fromUserAccount") or transfer.get("fromUser")
                )
                recipient = _safe_address(
                    transfer.get("toUserAccount") or transfer.get("toUser")
                )

                if sender:
                    _add_token_change(
                        token_changes,
                        sender,
                        mint,
                        parsed,
                        -1,
                        symbol,
                    )
                    explicit_token_pairs.add((sender, mint))
                    labels_by_wallet[sender].add("explicit_token_transfer")
                    if recipient and recipient != sender:
                        counterparties[sender].add(recipient)

                if recipient:
                    _add_token_change(
                        token_changes,
                        recipient,
                        mint,
                        parsed,
                        1,
                        symbol,
                    )
                    explicit_token_pairs.add((recipient, mint))
                    labels_by_wallet[recipient].add("explicit_token_transfer")
                    if sender and sender != recipient:
                        counterparties[recipient].add(sender)

        balance_movements: list[_TokenMovement] = []
        seen_balance_movements: set[tuple[Any, ...]] = set()

        for change, parent_account in _iter_balance_change_records(transaction):
            wallet = _safe_address(
                change.get("userAccount")
                or change.get("owner")
                or change.get("wallet")
                or parent_account
            )
            mint = _safe_address(change.get("mint"))
            parsed = _parse_token_amount(change)
            if wallet is None or mint is None or parsed is None or parsed.amount == 0:
                continue

            token_account = _safe_address(
                change.get("tokenAccount") or parent_account
            )
            movement_key = (
                wallet,
                mint,
                token_account,
                parsed.amount,
                parsed.raw_amount,
                parsed.decimals,
            )
            if movement_key in seen_balance_movements:
                continue
            seen_balance_movements.add(movement_key)
            balance_movements.append(
                _TokenMovement(
                    wallet=wallet,
                    mint=mint,
                    parsed=parsed,
                    symbol=_token_symbol(change),
                    token_account=token_account,
                )
            )

        for movement in balance_movements:
            if (movement.wallet, movement.mint) in explicit_token_pairs:
                continue
            _add_token_change(
                token_changes,
                movement.wallet,
                movement.mint,
                movement.parsed,
                1,
                movement.symbol,
            )
            labels_by_wallet[movement.wallet].add("token_balance_change")

        account_data = transaction.get("accountData")
        if isinstance(account_data, list):
            for account_record in account_data:
                if not isinstance(account_record, dict):
                    continue
                wallet = _safe_address(account_record.get("account"))
                lamports = _safe_integer(account_record.get("nativeBalanceChange"))
                if wallet and lamports:
                    fallback_sol_lamports[wallet] += lamports
                    labels_by_wallet[wallet].add("native_balance_change")

        fee_lamports = _safe_nonnegative_integer(transaction.get("fee")) or 0
        fee_payer = _safe_address(transaction.get("feePayer"))
        if fee_payer and fee_lamports:
            labels_by_wallet[fee_payer].add("transaction_fee")

        wallets = (
            set(explicit_sol_lamports)
            | set(fallback_sol_lamports)
            | set(token_changes)
        )
        if fee_payer and fee_lamports:
            wallets.add(fee_payer)

        for wallet in sorted(wallets):
            token_in, token_out = _build_token_deltas(token_changes[wallet])
            has_native_transfer = wallet in explicit_sol_lamports
            has_token_signal = bool(token_in or token_out)

            explicit_sol_delta = (
                Decimal(explicit_sol_lamports[wallet]) / LAMPORTS_PER_SOL
            )

            if has_native_transfer or has_token_signal:
                sol_lamports = explicit_sol_lamports[wallet]
                if wallet == fee_payer:
                    sol_lamports -= fee_lamports
                has_balance_change = False
            elif wallet in fallback_sol_lamports:
                sol_lamports = fallback_sol_lamports[wallet]
                has_balance_change = True
            else:
                sol_lamports = -fee_lamports if wallet == fee_payer else 0
                has_balance_change = bool(sol_lamports)

            event_type, intent, confidence = _classify_event(
                token_in=token_in,
                token_out=token_out,
                explicit_sol_delta=explicit_sol_delta,
                has_native_transfer=has_native_transfer,
                has_balance_change=has_balance_change,
            )

            labels = labels_by_wallet[wallet]
            if event_type == "dex_swap":
                labels.add("deterministic_swap_pattern")
            if any(delta.mint in STABLECOIN_MINTS for delta in token_in + token_out):
                labels.add("stablecoin_flow")

            wallet_counterparties = counterparties[wallet]
            counterparty = (
                next(iter(wallet_counterparties))
                if len(wallet_counterparties) == 1
                else None
            )
            (
                enriched_labels,
                destination_category,
                program_categories,
            ) = _enrich_address_labels(
                labels=labels,
                counterparty=counterparty,
                program_ids=program_ids,
                label_store=label_store,
            )

            events.append(
                SemanticTransactionEvent(
                    wallet=wallet,
                    signature=signature,
                    timestamp=timestamp,
                    event_type=event_type,
                    intent=intent,
                    confidence=confidence,
                    sol_delta=sol_lamports / LAMPORTS_PER_SOL,
                    token_in=token_in,
                    token_out=token_out,
                    counterparty=counterparty,
                    program_ids=program_ids,
                    labels=enriched_labels,
                    destination_category=destination_category,
                    program_categories=program_categories,
                )
            )

    return _dedupe_events(events)
