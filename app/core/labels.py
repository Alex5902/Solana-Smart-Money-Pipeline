"""Local deterministic labels for known Solana addresses."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import base58
from pydantic import BaseModel, Field, field_validator


DEFAULT_LABELS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "address_labels.json"
)


class AddressLabel(BaseModel):
    address: str
    label: str
    category: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "local_static_labels"

    @field_validator("address")
    @classmethod
    def validate_address(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("address must be a string")

        address = value.strip()
        if not address:
            raise ValueError("address must not be empty")

        try:
            decoded = base58.b58decode(address)
        except ValueError:
            raise ValueError("address must be valid base58") from None

        if len(decoded) != 32:
            raise ValueError("address must decode to 32 bytes")

        return address

    @field_validator("label", "category", "source")
    @classmethod
    def validate_nonempty_text(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("label metadata must not be empty")
        return text


class AddressLabelStore:
    """In-memory lookup over a validated local JSON label registry."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._labels = self._load(self.path)

    @staticmethod
    def _load(path: Path) -> dict[str, AddressLabel]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ValueError(f"Address label file not found: {path}") from None
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Address label file contains invalid JSON: {path}"
            ) from error

        records: Any
        if isinstance(payload, dict):
            records = payload.get("labels")
        else:
            records = payload

        if not isinstance(records, list):
            raise ValueError("Address label file must contain a labels list")

        labels: dict[str, AddressLabel] = {}
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"Address label at index {index} must be an object")

            try:
                address_label = AddressLabel.model_validate(record)
            except ValueError as error:
                raise ValueError(
                    f"Invalid address label at index {index}: {error}"
                ) from error

            if address_label.address in labels:
                raise ValueError(
                    f"Duplicate address label: {address_label.address}"
                )
            labels[address_label.address] = address_label

        return labels

    def get(self, address: str) -> AddressLabel | None:
        if not isinstance(address, str):
            return None
        return self._labels.get(address.strip())

    def label_for(self, address: str) -> str | None:
        address_label = self.get(address)
        return address_label.label if address_label else None

    def category_for(self, address: str) -> str | None:
        address_label = self.get(address)
        return address_label.category if address_label else None

    def labels_for(self, addresses: list[str]) -> list[AddressLabel]:
        labels: list[AddressLabel] = []
        seen: set[str] = set()

        for address in addresses:
            address_label = self.get(address)
            if address_label is None or address_label.address in seen:
                continue
            seen.add(address_label.address)
            labels.append(address_label)

        return labels


@lru_cache(maxsize=1)
def load_default_label_store() -> AddressLabelStore:
    return AddressLabelStore(DEFAULT_LABELS_PATH)
