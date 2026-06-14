# Helius Payload Validation

The fixtures in `tests/fixtures/helius/` are synthetic but follow the shape of
Helius enhanced webhook list payloads. They exercise native transfers, SPL
token transfers, Jupiter-style swaps, ambiguous balance changes, and
multi-wallet transactions.

## Run The Tests

Run only the realistic fixture validation suite:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_helius_fixtures -v
```

Run the complete project suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Inspect A Payload

The inspection command runs locally and does not require Redis, FastAPI, or a
network connection:

```powershell
.\.venv\Scripts\python.exe scripts\inspect_payload.py `
  --file tests\fixtures\helius\jupiter_swap_buy.json
```

It prints:

1. Legacy outgoing native SOL wallet transactions.
2. Semantic events.
3. Deterministic event scores.
4. Explainable rule alerts.

## Replay A Payload

Start Redis and the backend, then replay a fixture:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload

.\.venv\Scripts\python.exe scripts\replay_webhook.py `
  --file tests\fixtures\helius\jupiter_swap_buy.json `
  --backend http://localhost:8000 `
  --secret "your-local-webhook-secret"
```

Alternatively, use the environment variable:

```powershell
$env:HELIUS_WEBHOOK_SECRET = "your-local-webhook-secret"
.\.venv\Scripts\python.exe scripts\replay_webhook.py `
  --file tests\fixtures\helius\native_transfer.json
```

The replay tool uses only Python's standard library and sends the payload to
the selected backend's `/webhook` endpoint.

## Private Real Payloads

Store private captures under:

```text
private_fixtures/helius/
```

The entire `private_fixtures/` tree is ignored by Git and excluded from the
Docker build context. Real payloads can reveal monitored wallets, signatures,
memos, counterparties, and strategy timing, so do not commit them even after
removing API credentials.

Keep each capture as the original non-empty JSON list expected by the Helius
webhook. Before saving or sharing a payload:

1. Remove authorization headers, webhook secrets, API keys, and unrelated
   request metadata.
2. Treat wallet addresses, signatures, memos, and transaction descriptions as
   potentially sensitive.
3. Do not move real captures into `tests/fixtures/helius/`.
4. Run `scripts/inspect_payload.py` locally before replaying them.

Inspect every JSON payload recursively and continue past file-level failures:

```powershell
.\.venv\Scripts\python.exe scripts\batch_inspect_payloads.py `
  --dir private_fixtures\helius
```

The command exits nonzero when any file fails to parse and reports transaction,
semantic event, alert, quality flag, buy, sell, and unknown counts per file.

Generate an aggregate Markdown report:

```powershell
.\.venv\Scripts\python.exe scripts\private_fixture_report.py `
  --dir private_fixtures\helius
```

The report is written to `reports/private_fixture_report.md`. That generated
file is also ignored by Git. It contains aggregate event types, intents,
quality flags, parser errors, and zero-event files; full wallet addresses are
omitted.

The parser, inspector, and fixture tests do not fetch external data.
