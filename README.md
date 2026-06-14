# Real-Time Solana Smart Money Pipeline

A fee-aware, asynchronous Solana wallet anomaly pipeline built for a strict
free-tier footprint: Helius webhooks, an Upstash Redis rolling window, a
scikit-learn Isolation Forest, a FastAPI ingestion service, and a Streamlit
dashboard.

## Architecture

```text
Helius webhook
  -> POST /webhook with Authorization secret
  -> aggregate outgoing nativeTransfers by wallet and transaction
  -> deduct actual Helius fee or the 5,000-lamport standard fallback
  -> append atomically to the wallet's deduplicated last-20 Redis window
  -> calculate features for windows with at least 3 transactions
  -> score with the pre-trained Isolation Forest
  -> persist Smart Money / High Intent alerts
  -> Streamlit polls GET /alerts
```

The model receives three values:

| Feature | Definition |
| --- | --- |
| Interval variance | Population variance of seconds between wallet transactions |
| Sizing CV | Standard deviation of gross transfer sizes divided by their mean |
| Net capital velocity | Sum of fee-deducted transfer sizes in SOL divided by elapsed seconds |

The fee is deducted once after outgoing transfers are aggregated for each wallet
inside one Solana transaction. Net amounts are floored at zero, which keeps
fee-heavy micro-transfers from producing false velocity signals.

## Project Layout

```text
app/main.py             FastAPI routes and webhook processing
app/core/config.py      Environment-backed Pydantic settings
app/core/redis.py       Async Redis rolling windows and alert store
app/ml/features.py      Helius parsing and fee-aware features
app/ml/train.py         Synthetic baseline training script
app/ml/inference.py     Isolation Forest loading and live prediction
dashboard/app.py        Auto-refreshing Streamlit dashboard
Dockerfile              Multi-stage API/dashboard image
```

## Local Setup

Run Redis locally (or use a `rediss://` hosted Redis URL), then configure the app:

```bash
cp .env.example .env
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m app.ml.train
uvicorn app.main:app --reload --port 8000
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

In another terminal, start the dashboard:

```bash
streamlit run dashboard/app.py --server.port 8501
```

Open `http://localhost:8501`. The API docs are available at
`http://localhost:8000/docs`.

## Environment Variables

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `HELIUS_WEBHOOK_SECRET` | Yes | Empty | Exact value expected in the webhook `Authorization` header |
| `REDIS_URL` | Yes in production | `redis://localhost:6379/0` | Upstash TLS URLs use `rediss://` |
| `MODEL_PATH` | No | `models/anomaly_forest.joblib` | Trained artifact location |
| `MAX_WEBHOOK_BYTES` | No | `2000000` | Maximum accepted `/webhook` request body |
| `BACKEND_URL` | Dashboard only | `http://localhost:8000` | API URL polled by Streamlit |
| `DASHBOARD_REFRESH_SECONDS` | No | `5` | Dashboard refresh cadence |
| `RADAR_LIMIT` | No | `150` | Dashboard radar/feed request limit |
| `BACKEND_TIMEOUT_SECONDS` | No | `4` | Dashboard API timeout |
| `SERVICE` | Docker only | `api` | Run `api` or `dashboard` from the shared image |

See [`.env.example`](.env.example) for Redis retention, rolling-window, alert,
event, and radar limits. A missing Redis connection, model artifact, or webhook
secret leaves the API running but makes `GET /health` return HTTP 503 with a
machine-readable `degraded` response. The webhook remains unavailable until its
secret is configured.

## Helius Webhook

Configure the Helius webhook URL as `https://your-api.example/webhook` and add
an `Authorization` header whose value exactly matches `HELIUS_WEBHOOK_SECRET`.
The receiver accepts Helius enhanced transaction lists and processes their
`nativeTransfers`.

Example:

```bash
curl -X POST http://localhost:8000/webhook \
  -H "Authorization: replace-with-a-long-random-secret" \
  -H "Content-Type: application/json" \
  -d '[{"signature":"demo-1","timestamp":1700000000,"nativeTransfers":[{"fromUser":"wallet-a","toUser":"wallet-b","amount":1000000000}]}]'
```

## Docker Compose

Copy the environment template, replace the webhook secret, and start all three
services:

```bash
cp .env.example .env
docker compose up --build
```

Compose runs `redis:7-alpine`, the FastAPI service on port 8000, and the
Streamlit dashboard on port 8501. Redis data is kept in the named
`redis-data` volume. Stop the stack with:

```bash
docker compose down
```

In a second terminal, run the deterministic deployment smoke test:

```bash
python scripts/smoke_compose.py \
  --backend http://localhost:8000 \
  --allow-degraded-health
```

The smoke test checks `/health`, `/radar`, `/alerts`, `/wallets`,
`/accumulation`, `/distribution`, `/edge`, and `/quality`. Omit
`--allow-degraded-health` when Redis, the model, and the webhook secret must all
be ready.

Replay a realistic fixture and re-check the data-bearing endpoints:

```bash
python scripts/smoke_compose.py \
  --backend http://localhost:8000 \
  --fixture tests/fixtures/helius/jupiter_swap_buy.json \
  --secret replace-with-a-long-random-secret
```

Use the same secret configured as `HELIUS_WEBHOOK_SECRET` in `.env`.

The Dockerfile builds one non-root image for both application processes. Build
or run an individual service with:

```bash
docker build -t solana-smart-money .
docker run --rm -p 8000:8000 --env-file .env \
  -e SERVICE=api solana-smart-money

docker run --rm -p 8501:8501 -e SERVICE=dashboard \
  -e BACKEND_URL=https://your-api.example solana-smart-money
```

The image copies `models/`, `app/data/`, and `data/token_prices/`. If the model
artifact is absent during the build, the deterministic training command creates
it.

## Free-Tier Hosting

For Render or a similar container host, deploy the same Dockerfile as two web
services. Set `SERVICE=api` on the backend with `REDIS_URL`,
`HELIUS_WEBHOOK_SECRET`, `MODEL_PATH=/app/models/anomaly_forest.joblib`, and
`ENVIRONMENT=production`. Set `SERVICE=dashboard` on the UI service with
`BACKEND_URL` pointing to the public API.

For a Docker-based Hugging Face Space, use the image as the dashboard service
with `SERVICE=dashboard`, `PORT=7860`, and an externally hosted backend URL.
The API and Redis still need separate services. Local price CSV files are
build-time assets; ephemeral container filesystems should not be treated as
persistent storage.

No CORS middleware is enabled because Streamlit calls the API server-to-server
from Python rather than from browser JavaScript.

## Model And Fixture Utilities

Generate or refresh the Isolation Forest artifact:

```bash
python -m app.ml.train
```

Inspect a fixture without Redis or FastAPI:

```bash
python scripts/inspect_payload.py --file tests/fixtures/helius/jupiter_swap_buy.json
```

Replay a fixture into a running backend:

```bash
python scripts/replay_webhook.py \
  --file tests/fixtures/helius/jupiter_swap_buy.json \
  --backend http://localhost:8000 \
  --secret replace-with-a-long-random-secret
```

## Verification

```bash
python -m unittest discover -s tests -v
curl -i http://localhost:8000/health
```

This detector identifies statistical outliers, not guaranteed investment
opportunities. Treat alerts as research inputs rather than trading advice.
