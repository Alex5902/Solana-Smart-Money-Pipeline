# extracts outgoing Solana wallet transactions from webhook payloads
# converts a wallet's recent transactions into 3 numerical ML features

from __future__ import annotations # delays evaluation of type hints; avoids NameError when types reference things that may not exist yet

from collections import defaultdict # automatically starts missing values at 0
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator # define structured validated data objects

import base58


LAMPORTS_PER_SOL = 1_000_000_000
FEATURE_NAMES = (
    "interval_variance",    # variance of time gaps between transactions
    "sizing_cv",            # variation in transaction size
    "net_capital_velocity", # net SOL movement per second
)


class PayloadValidationError(ValueError):
    """Raised when a webhook contains malformed native transfer data."""


# validated pydantic model representing one outgoing wallet transaction
class WalletTransaction(BaseModel):
    wallet: str = Field(min_length=1, max_length=128)   # wallet address must be a string         # DOESN'T VERIFY IF IS A VALID SOL ADDRESS
    gross_amount_lamports: int = Field(gt=0)            # total outgoing amountt
    fee_lamports: int = Field(ge=0)                     # transaction fee in lamports
    net_amount_lamports: int = Field(ge=0)              # transfer amount after fees
    timestamp: int = Field(gt=0)                        # timestamp in seconds
    signature: str | None = None                        # optional transaction signature

    @field_validator("wallet")
    @classmethod
    def validate_wallet(cls, value: str) -> str:
        return _validate_solana_address(value, "wallet")


# output feature object for a wallet
class WalletFeatures(BaseModel):
    interval_variance: float = Field(ge=0)      # variance of time intervals between transactions
    sizing_cv: float = Field(ge=0)              # coefficient of variation for transaction sizes (sd/mean)
    net_capital_velocity: float = Field(ge=0)   # net outgoing SOL / time
    transaction_count: int = Field(ge=3)        # number of transactions used to calculate the features

    # turns feature object into numpy array
    def as_vector(self) -> np.ndarray:
        return np.asarray(
            [getattr(self, feature_name) for feature_name in FEATURE_NAMES],
            dtype=np.float64,
        )

# leading underscore means "internal function, not intended to be imported elsewhere"
def _parse_positive_lamports(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise PayloadValidationError(f"{field_name} must be a positive integer")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise PayloadValidationError(f"{field_name} must be a positive integer") from None # "from None" hides internal exception chain
    if not parsed.is_finite() or parsed <= 0 or parsed != parsed.to_integral_value():
        raise PayloadValidationError(f"{field_name} must be a positive integer")
    return int(parsed)


def _parse_fee_lamports(value: Any, default_fee_lamports: int) -> int:
    if value is None:
        return default_fee_lamports # modelling assumption to default to 5000 lamports
    if isinstance(value, bool):
        raise PayloadValidationError("fee must be a non-negative integer")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise PayloadValidationError("fee must be a non-negative integer") from None
    if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
        raise PayloadValidationError("fee must be a non-negative integer")
    return int(parsed)


def _parse_timestamp(value: Any) -> int:
    if isinstance(value, bool):
        raise PayloadValidationError("timestamp must be a positive Unix timestamp")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise PayloadValidationError("timestamp must be a positive Unix timestamp") from None
    if not parsed.is_finite() or parsed <= 0 or parsed != parsed.to_integral_value():
        raise PayloadValidationError("timestamp must be a positive Unix timestamp")
    return int(parsed)


def _validate_solana_address(value: Any, field_name: str = "wallet") -> str:
    if not isinstance(value, str):
        raise PayloadValidationError(f"{field_name} must be a string")

    wallet = value.strip()

    if not wallet:
        raise PayloadValidationError(f"{field_name} must be a non-empty wallet address")

    try:
        decoded = base58.b58decode(wallet)
    except ValueError:
        raise PayloadValidationError(f"{field_name} must be a valid base58 Solana address") from None

    if len(decoded) != 32:
        raise PayloadValidationError(f"{field_name} must decode to 32 bytes")

    return wallet


# takes raw webhook paylod and returns a list of cleaned WalletTransaction objects
def extract_wallet_transactions(
    payload: Any,
    default_fee_lamports: int = 5_000,
) -> list[WalletTransaction]:
    """
    Extract one outgoing record per wallet and Helius transaction.

    Supports:
    1. Helius nativeTransfers
    2. Simple test fixture shape: fromUserAccount + amount
    """

    if not isinstance(payload, list) or not payload:
        raise PayloadValidationError("Webhook body must be a non-empty transaction list")

    extracted: list[WalletTransaction] = [] # to store cleaned wallet transaction objects

    for transaction_index, transaction in enumerate(payload):
        if not isinstance(transaction, dict):
            raise PayloadValidationError(
                f"Transaction at index {transaction_index} must be an object"
            )

        transfers = transaction.get("nativeTransfers")

        gross_by_wallet: defaultdict[str, int] = defaultdict(int)

        # simple local test fixture support
        if transfers is None and ("fromUserAccount" in transaction or "fromUser" in transaction) and "amount" in transaction:
            transfers = [transaction]

        # first try nativeTransfers if present
        if transfers is not None:
            if not isinstance(transfers, list):
                raise PayloadValidationError(
                    f"nativeTransfers at index {transaction_index} must be a list"
                )

            for transfer_index, transfer in enumerate(transfers):
                if not isinstance(transfer, dict):
                    raise PayloadValidationError(
                        f"Transfer {transfer_index} in transaction {transaction_index} must be an object"
                    )

                wallet = transfer.get("fromUserAccount") or transfer.get("fromUser") # get sender's wallet
                if wallet is None:
                    continue

                wallet = _validate_solana_address(
                    wallet,
                    "fromUserAccount/fromUser",
                )

                if "amount" not in transfer:
                    raise PayloadValidationError("Outgoing native transfer is missing amount")

                # adds to the wallet's gross outgoing amount
                gross_by_wallet[wallet] += _parse_positive_lamports(
                    transfer["amount"],
                    "amount",
                )

        if not gross_by_wallet:
            continue

        timestamp = _parse_timestamp(transaction.get("timestamp"))

        fee_lamports = _parse_fee_lamports(
            transaction.get("fee"),
            default_fee_lamports,
        )

        signature_value = transaction.get("signature")
        signature = str(signature_value) if signature_value else None

        # creates WalletTransaction objects
        fee_payer_value = transaction.get("feePayer")
        fee_payer = fee_payer_value.strip() if isinstance(fee_payer_value, str) else None

        # fallback: if Helius doesn't provide a feePayer, assume one sender paid the fee
        if fee_payer is None and len(gross_by_wallet) == 1:
            fee_payer = next(iter(gross_by_wallet))

        for wallet, gross_lamports in gross_by_wallet.items():
            wallet_fee_lamports = fee_lamports if wallet == fee_payer else 0

            extracted.append(
                WalletTransaction(
                    wallet=wallet,
                    gross_amount_lamports=gross_lamports,
                    fee_lamports=wallet_fee_lamports,
                    net_amount_lamports=max(gross_lamports - wallet_fee_lamports, 0),
                    timestamp=timestamp,
                    signature=signature,
                )
            )

    return extracted


# remove duplicate transactions
def dedupe_wallet_transactions(
    transactions: list[WalletTransaction],
) -> list[WalletTransaction]:
    """Remove duplicate wallet transactions by signature when available."""

    seen: set[tuple[str, str]] = set()
    deduped: list[WalletTransaction] = []

    for transaction in transactions:
        if transaction.signature is None:
            deduped.append(transaction)
            continue

        dedupe_key = (transaction.wallet, transaction.signature)

        if dedupe_key in seen:
            continue

        seen.add(dedupe_key)
        deduped.append(transaction)

    return deduped


# calculate wallet features
def calculate_wallet_features(
    transactions: list[WalletTransaction],
) -> WalletFeatures | None:
    """Calculate the three model features for a wallet rolling window."""

    transactions = dedupe_wallet_transactions(transactions)

    if len(transactions) < 3:
        return None

    ordered = sorted(transactions, key=lambda transaction: transaction.timestamp)
    timestamps = np.asarray([transaction.timestamp for transaction in ordered], dtype=np.float64)
    gross_amounts_sol = np.asarray(
        [transaction.gross_amount_lamports / LAMPORTS_PER_SOL for transaction in ordered],
        dtype=np.float64,
    )
    net_amounts_sol = np.asarray(
        [transaction.net_amount_lamports / LAMPORTS_PER_SOL for transaction in ordered],
        dtype=np.float64,
    )

    intervals = np.diff(timestamps)
    interval_variance = float(np.var(intervals))
    mean_trade_size = float(np.mean(gross_amounts_sol))
    sizing_cv = (
        float(np.std(gross_amounts_sol) / mean_trade_size)
        if mean_trade_size > 0
        else 0.0
    )

    # a one-second floor keeps simultaneous webhook events finite and conservative
    elapsed_seconds = max(float(timestamps[-1] - timestamps[0]), 1.0)
    net_capital_velocity = float(np.sum(net_amounts_sol) / elapsed_seconds)

    return WalletFeatures(
        interval_variance=interval_variance,
        sizing_cv=sizing_cv,
        net_capital_velocity=net_capital_velocity,
        transaction_count=len(ordered),
    )
