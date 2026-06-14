# helius webhook 
# feature extraction
# redis rolling window
# ML inference
# redis alerts/dashboard endpoints

from __future__ import annotations

import asyncio # for concurrency / timeouts / thread offloading
import hmac # safe secret comparison
import logging
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager # used for FastAPI lifespan startup/shutdown
from datetime import datetime, timezone
from typing import Annotated, Any

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from redis.exceptions import RedisError

from app.core.config import get_settings
from app.core.http import WebhookBodyLimitMiddleware
from app.core.redis import RedisStore
from app.ml.edge import summarize_wallet_edge
from app.ml.events import (
    SemanticTransactionEvent,
    SemanticPayloadValidationError,
    extract_semantic_events,
)
from app.ml.features import (
    PayloadValidationError,
    WalletFeatures,
    WalletTransaction,
    calculate_wallet_features,
    extract_wallet_transactions,
)
from app.ml.inference import IsolationForestDetector, ModelNotReadyError
from app.ml.profiles import WalletProfile, update_wallet_profile
from app.ml.quality import quality_flags_for_transaction_record
from app.ml.rules import generate_rule_alerts
from app.ml.scoring import score_semantic_events
from app.ml.token_memory import (
    WalletTokenPosition,
    extract_wallet_token_updates,
    update_wallet_token_position,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)
settings = get_settings()


class SmartMoneyAlert(BaseModel):
    alert_id: str
    wallet: str
    label: str
    anomaly_score: float
    timestamp: float
    detected_at: str
    transaction_count: int
    interval_variance: float
    sizing_cv: float
    net_capital_velocity: float


class WalletProcessingResult(BaseModel):
    evaluated: bool
    alert: SmartMoneyAlert | None = None

# runs startup and shutdown logic
@asynccontextmanager
async def lifespan(app: FastAPI):
    # creates redis and model detector
    store = RedisStore(settings)
    detector = IsolationForestDetector(settings.resolved_model_path)
    # stores shared app services
    app.state.redis_store = store
    app.state.detector = detector

    # attempt redis connection
    try:
        await asyncio.wait_for(
            store.connect(),
            timeout=settings.redis_socket_timeout_seconds + 1,
        )
        logger.info("Connected to Redis")
    except (TimeoutError, RedisError) as error:
        logger.warning("Redis unavailable during startup: %s", error)

    try:
        detector.load()
        logger.info("Loaded Isolation Forest from %s", detector.model_path)
    except ModelNotReadyError as error:
        logger.warning("Model unavailable during startup: %s", error)

    if not settings.helius_webhook_secret.get_secret_value():
        logger.warning(
            "HELIUS_WEBHOOK_SECRET is not configured; /webhook is unavailable"
        )

    yield # yeilds control to app

    await store.close()


# fastAPI initialisation
app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    WebhookBodyLimitMiddleware,
    max_bytes=settings.max_webhook_bytes,
)


# get redis from app state
def get_store(request: Request) -> RedisStore:
    return request.app.state.redis_store


# get model from app state
def get_detector(request: Request) -> IsolationForestDetector:
    return request.app.state.detector


# webhook secret validation; fastAPI injects the authorisation header
def require_webhook_secret(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    expected_secret = settings.helius_webhook_secret.get_secret_value()

    if not expected_secret:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="HELIUS_WEBHOOK_SECRET is not configured",
        )

    provided = authorization or ""
    if provided.startswith("Bearer "):
        provided = provided.removeprefix("Bearer ").strip()

    if not hmac.compare_digest(provided, expected_secret):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid webhook authorization",
        )


def utc_iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def build_observation(
    wallet: str,
    features: WalletFeatures,
    anomaly_score: float,
    label: str,
    is_anomaly: bool,
    timestamp: float,
) -> dict[str, Any]:
    return {
        "observation_id": f"obs:{timestamp:.6f}:{wallet}:{uuid.uuid4().hex[:10]}",
        "wallet": wallet,
        "label": label,
        "is_anomaly": is_anomaly,
        "anomaly_score": float(anomaly_score),
        "timestamp": timestamp,
        "detected_at": utc_iso(timestamp),
        "transaction_count": features.transaction_count,
        "interval_variance": features.interval_variance,
        "sizing_cv": features.sizing_cv,
        "net_capital_velocity": features.net_capital_velocity,
    }


def build_alert(
    wallet: str,
    features: WalletFeatures,
    anomaly_score: float,
    label: str,
    timestamp: float,
) -> SmartMoneyAlert:
    return SmartMoneyAlert(
        alert_id=f"alert:{timestamp:.6f}:{wallet}:{uuid.uuid4().hex[:10]}", # random alert ids
        wallet=wallet,
        label=label,
        anomaly_score=float(anomaly_score),
        timestamp=timestamp,
        detected_at=utc_iso(timestamp),
        transaction_count=features.transaction_count,
        interval_variance=features.interval_variance,
        sizing_cv=features.sizing_cv,
        net_capital_velocity=features.net_capital_velocity,
    )


async def process_wallet_window(
    wallet: str,
    transactions: list[WalletTransaction],
    store: RedisStore,
    detector: IsolationForestDetector,
    semaphore: asyncio.Semaphore,
) -> WalletProcessingResult:
    async with semaphore: # limits concurrency; protects redis and cpu when webhook contains many wallets
        window = await store.append_wallet_transactions(wallet, transactions) # stores new wallet transactions and returns updated rolling window
        features = calculate_wallet_features(window) # internal variance, sizing cv, net capital velocity

        # wallet needs at least 3 transactions
        if features is None:
            return WalletProcessingResult(evaluated=False)

        # runs model prediction in a thread
        prediction = await asyncio.to_thread(detector.predict, features)
        timestamp = time.time()

        label = prediction.label if prediction.is_anomaly else "baseline"
        observation = build_observation(
            wallet=wallet,
            features=features,
            anomaly_score=prediction.anomaly_score,
            label=label,
            is_anomaly=prediction.is_anomaly,
            timestamp=timestamp,
        )
        await store.save_observation(observation)

        if not prediction.is_anomaly:
            return WalletProcessingResult(evaluated=True)

        alert = build_alert(
            wallet=wallet,
            features=features,
            anomaly_score=prediction.anomaly_score,
            label=prediction.label,
            timestamp=timestamp,
        )
        await store.save_alert(alert.model_dump())

        return WalletProcessingResult(evaluated=True, alert=alert)


@app.get("/")
async def root() -> dict[str, str]:
    return {
        "service": settings.app_name,
        "docs": "/docs",
        "health": "/health",
        "alerts": "/alerts",
        "radar": "/radar",
        "wallets": "/wallets",
        "accumulation": "/accumulation",
        "distribution": "/distribution",
        "edge": "/edge",
        "quality": "/quality",
    }


@app.get("/health")
async def health(
    store: Annotated[RedisStore, Depends(get_store)],
    detector: Annotated[IsolationForestDetector, Depends(get_detector)],
) -> JSONResponse:
    try:
        redis_healthy = await asyncio.wait_for(
            store.is_healthy(),
            timeout=settings.redis_healthcheck_timeout_seconds,
        )
    except (TimeoutError, asyncio.TimeoutError, RedisError):
        redis_healthy = False

    model_ready = detector.is_ready
    webhook_secret_configured = bool(
        settings.helius_webhook_secret.get_secret_value()
    )
    healthy = redis_healthy and model_ready and webhook_secret_configured

    return JSONResponse(
        status_code=status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "healthy" if healthy else "degraded",
            "redis": "connected" if redis_healthy else "unavailable",
            "model": "ready" if model_ready else "unavailable",
            "webhook_secret_configured": webhook_secret_configured,
            "max_webhook_bytes": settings.max_webhook_bytes,
        },
    )


@app.post("/webhook", dependencies=[Depends(require_webhook_secret)])
async def receive_webhook(
    payload: Annotated[Any, Body()],
    store: Annotated[RedisStore, Depends(get_store)],
    detector: Annotated[IsolationForestDetector, Depends(get_detector)],
) -> dict[str, Any]:
    try:
        extracted = extract_wallet_transactions(
            payload,
            default_fee_lamports=settings.solana_default_fee_lamports,
        )
    except PayloadValidationError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    try:
        semantic_events = extract_semantic_events(payload)
    except SemanticPayloadValidationError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from error

    semantic_scores = score_semantic_events(semantic_events)
    rule_alerts = generate_rule_alerts(semantic_events, semantic_scores)
    scored_semantic_events: list[dict[str, Any]] = []

    for event, event_score in zip(
        semantic_events,
        semantic_scores,
        strict=True,
    ):
        record = event.model_dump()
        record.update(
            {
                "whale_score": event_score.whale_score,
                "intent_score": event_score.intent_score,
                "risk_score": event_score.risk_score,
                "total_score": event_score.total_score,
                "score_reasons": event_score.reasons,
            }
        )
        record["quality_flags"] = quality_flags_for_transaction_record(record)
        scored_semantic_events.append(record)

    feed_events = scored_semantic_events if semantic_events else extracted

    try:
        transaction_events_saved = await store.save_transaction_events(feed_events)
        for rule_alert in rule_alerts:
            await store.save_alert(rule_alert.model_dump())

        updated_profile_wallets: set[str] = set()
        for event, event_score in zip(
            semantic_events,
            semantic_scores,
            strict=True,
        ):
            stored_profile = await store.get_wallet_profile(event.wallet)
            current_profile = (
                WalletProfile.model_validate(stored_profile)
                if stored_profile is not None
                else None
            )
            updated_profile = update_wallet_profile(
                current_profile,
                event,
                event_score,
            )
            await store.save_wallet_profile(updated_profile.model_dump())
            updated_profile_wallets.add(event.wallet)

        updated_token_positions: set[tuple[str, str]] = set()
        for event in semantic_events:
            event_updates = extract_wallet_token_updates([event])
            for event_update in event_updates:
                stored_position = await store.get_wallet_token_position(
                    event_update.wallet,
                    event_update.mint,
                )
                current_position = (
                    WalletTokenPosition.model_validate(stored_position)
                    if stored_position is not None
                    else WalletTokenPosition(
                        wallet=event_update.wallet,
                        mint=event_update.mint,
                        symbol=event_update.symbol,
                        first_seen=None,
                        last_seen=None,
                    )
                )
                updated_position = update_wallet_token_position(
                    current_position,
                    event,
                )
                await store.save_wallet_token_position(
                    updated_position.model_dump()
                )
                updated_token_positions.add(
                    (updated_position.wallet, updated_position.mint)
                )
    except RedisError as error:
        logger.exception("Redis failed while saving semantic records")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    wallet_profiles_updated = len(updated_profile_wallets)
    wallet_token_positions_updated = len(updated_token_positions)
    semantic_events_saved = (
        transaction_events_saved if semantic_events else 0
    )
    legacy_events_saved = (
        transaction_events_saved if not semantic_events else 0
    )

    if not detector.is_ready:
        return {
            "status": "accepted",
            "model_ready": False,
            "message": "Transactions saved, but model is unavailable; no inference performed.",
            "webhook_transactions": len(payload) if isinstance(payload, list) else 1,
            "wallet_records_accepted": len(extracted),
            "semantic_events_saved": semantic_events_saved,
            "rule_alerts_created": len(rule_alerts),
            "wallet_profiles_updated": wallet_profiles_updated,
            "wallet_token_positions_updated": wallet_token_positions_updated,
            "raw_transactions_saved": transaction_events_saved,
            "legacy_events_saved": legacy_events_saved,
            "wallets_updated": 0,
            "wallets_evaluated": 0,
            "flagged_wallets": [],
        }

    transactions_by_wallet: defaultdict[str, list[WalletTransaction]] = defaultdict(list)
    for transaction in extracted:
        transactions_by_wallet[transaction.wallet].append(transaction)

    semaphore = asyncio.Semaphore(settings.wallet_processing_concurrency)

    try:
        results = await asyncio.gather(
            *(
                process_wallet_window(
                    wallet,
                    transactions,
                    store,
                    detector,
                    semaphore,
                )
                for wallet, transactions in transactions_by_wallet.items()
            )
        )
    except RedisError as error:
        logger.exception("Redis failed while processing webhook")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error
    except ModelNotReadyError as error:
        logger.warning("Model became unavailable while processing webhook: %s", error)
        return {
            "status": "accepted",
            "model_ready": False,
            "message": "Transactions saved, but model is unavailable; no inference performed.",
            "webhook_transactions": len(payload) if isinstance(payload, list) else 1,
            "wallet_records_accepted": len(extracted),
            "semantic_events_saved": semantic_events_saved,
            "rule_alerts_created": len(rule_alerts),
            "wallet_profiles_updated": wallet_profiles_updated,
            "wallet_token_positions_updated": wallet_token_positions_updated,
            "raw_transactions_saved": transaction_events_saved,
            "legacy_events_saved": legacy_events_saved,
            "wallets_updated": 0,
            "wallets_evaluated": 0,
            "flagged_wallets": [],
        }

    flagged_wallets = [
        result.alert.model_dump()
        for result in results
        if result.alert is not None
    ]

    return {
        "status": "accepted",
        "model_ready": True,
        "webhook_transactions": len(payload) if isinstance(payload, list) else 1,
        "wallet_records_accepted": len(extracted),
        "semantic_events_saved": semantic_events_saved,
        "rule_alerts_created": len(rule_alerts),
        "wallet_profiles_updated": wallet_profiles_updated,
        "wallet_token_positions_updated": wallet_token_positions_updated,
        "raw_transactions_saved": transaction_events_saved,
        "legacy_events_saved": legacy_events_saved,
        "wallets_updated": len(transactions_by_wallet),
        "wallets_evaluated": sum(result.evaluated for result in results),
        "flagged_wallets": flagged_wallets,
    }


@app.get("/alerts")
async def list_alerts(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    try:
        alerts = await store.list_alerts(limit)
    except RedisError as error:
        logger.exception("Redis failed while listing alerts")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    return {
        "count": len(alerts),
        "alerts": alerts,
    }


@app.get("/wallets")
async def list_wallets(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    try:
        wallets = await store.list_wallet_profiles(limit)
    except RedisError as error:
        logger.exception("Redis failed while listing wallet profiles")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    return {
        "count": len(wallets),
        "wallets": wallets,
    }


@app.get("/accumulation")
async def list_accumulation(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    try:
        positions = await store.list_accumulation_positions(limit)
    except RedisError as error:
        logger.exception("Redis failed while listing accumulation positions")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    return {
        "count": len(positions),
        "positions": positions,
    }


@app.get("/distribution")
async def list_distribution(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    try:
        positions = await store.list_distribution_positions(limit)
    except RedisError as error:
        logger.exception("Redis failed while listing distribution positions")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    return {
        "count": len(positions),
        "positions": positions,
    }


@app.get("/edge")
async def list_edge(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    try:
        wallets = await store.list_wallet_edge_summaries(limit)
    except RedisError as error:
        logger.exception("Redis failed while listing wallet edge summaries")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    return {
        "count": len(wallets),
        "wallets": wallets,
    }


def _semantic_event_from_record(
    record: dict[str, Any],
) -> SemanticTransactionEvent | None:
    if not record.get("event_type"):
        return None

    data = dict(record)
    data.setdefault("signature", None)
    data.setdefault("counterparty", None)
    data.setdefault("program_ids", [])
    data.setdefault("labels", [])
    data.setdefault("destination_category", "unknown")
    data.setdefault("program_categories", [])
    data.setdefault("token_in", [])
    data.setdefault("token_out", [])

    try:
        event = SemanticTransactionEvent.model_validate(data)
    except (ValidationError, ValueError, TypeError):
        return None

    if event.intent in {"probable_buy", "accumulation_candidate"}:
        return event if event.token_in else None
    if event.intent in {"probable_sell", "distribution_candidate"}:
        return event if event.token_out else None
    return None


@app.post("/admin/recompute-edge")
async def recompute_edge(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=10_000)] = 500,
    horizon_seconds: Annotated[
        int,
        Query(ge=60, le=31_536_000),
    ] = 86_400,
) -> dict[str, Any]:
    if settings.environment.strip().lower() != "development":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Not found",
        )

    try:
        records = await store.list_transaction_events(limit)
        semantic_events = [
            event
            for record in records
            if (event := _semantic_event_from_record(record)) is not None
        ]
        events_by_wallet: defaultdict[
            str,
            list[SemanticTransactionEvent],
        ] = defaultdict(list)
        for event in semantic_events:
            events_by_wallet[event.wallet].append(event)

        summaries = [
            summarize_wallet_edge(
                wallet,
                events_by_wallet[wallet],
                horizon_seconds=horizon_seconds,
            )
            for wallet in sorted(events_by_wallet)
        ]
        for summary in summaries:
            await store.save_wallet_edge_summary(summary.model_dump())
    except RedisError as error:
        logger.exception("Redis failed while recomputing wallet edge")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    return {
        "status": "completed",
        "events_scanned": len(records),
        "semantic_events_evaluated": len(semantic_events),
        "wallets_recomputed": len(summaries),
        "horizon_seconds": horizon_seconds,
    }


@app.get("/radar")
async def radar(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> dict[str, Any]:
    try:
        observations = await store.list_observations(limit)
        alerts = await store.list_alerts(min(limit, 500))
        transactions = await store.list_transaction_events(limit)
    except RedisError as error:
        logger.exception("Redis failed while loading radar data")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    return {
        "count": len(observations),
        "alert_count": len(alerts),
        "transaction_count": len(transactions),
        "observations": observations,
        "alerts": alerts,
        "transactions": transactions,
    }


@app.get("/quality")
async def list_quality_records(
    store: Annotated[RedisStore, Depends(get_store)],
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> dict[str, Any]:
    try:
        records = await store.list_transaction_events(limit)
    except RedisError as error:
        logger.exception("Redis failed while loading quality records")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Redis is temporarily unavailable",
        ) from error

    flagged_records: list[dict[str, Any]] = []
    for record in records:
        flags = list(
            dict.fromkeys(
                [
                    *list(record.get("quality_flags") or []),
                    *quality_flags_for_transaction_record(record),
                ]
            )
        )
        if not flags:
            continue
        flagged_record = dict(record)
        flagged_record["quality_flags"] = flags
        flagged_records.append(flagged_record)

    return {
        "count": len(flagged_records),
        "transactions": flagged_records,
    }
