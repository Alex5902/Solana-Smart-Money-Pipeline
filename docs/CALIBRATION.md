# Rule Threshold Calibration

The rule alert thresholds are deterministic policy choices, not learned model
parameters. A threshold that looks reasonable on one synthetic example may be
too noisy or too quiet on the transactions the pipeline actually observes.
Calibration measures that behavior against local fixtures without changing
production settings or calling external services.

## Run Calibration

Place private Helius payloads under `private_fixtures/helius/`, then run:

```powershell
.\.venv\Scripts\python.exe scripts\calibrate_rules.py `
  --dir private_fixtures\helius
```

The default grid evaluates every combination of:

```text
total score: 0.5, 0.6, 0.7, 0.8, 0.9
risk score:  0.5, 0.6, 0.7, 0.8, 0.9
whale score: 0.5, 0.6, 0.7, 0.8, 0.9
```

This produces 125 threshold sets and writes
`reports/rule_calibration.csv`. The generated CSV is ignored by Git.

Use a smaller custom grid while investigating a narrower range:

```powershell
.\.venv\Scripts\python.exe scripts\calibrate_rules.py `
  --dir private_fixtures\helius `
  --total-score-thresholds 0.65,0.7,0.75 `
  --risk-score-thresholds 0.65,0.7,0.75 `
  --whale-score-thresholds 0.7,0.75,0.8
```

Malformed files are reported and skipped so the CSV remains inspectable, but
the command exits nonzero because an incomplete fixture sample can bias the
calibration.

## Interpret The Output

`alerts_per_100_events` normalizes alert volume across fixture collections:

- `5` means approximately five alerts for every 100 semantic events.
- `100` means approximately one alert per event.
- Values above `100` are possible because one event can trigger several
  explainable rule types.

Review the per-type columns as well as the total. A low overall rate can still
hide an overactive CEX-risk or large-activity rule.

Lower alert volume is usually preferable to a noisy feed. Every alert consumes
review attention, and repeated weak alerts make genuinely unusual activity
harder to notice. The best threshold set is not necessarily the quietest one;
it should preserve examples that are convincing after manual payload review
while suppressing routine transfers and ambiguous events.

## Adjust Production Thresholds

The calibration script passes an immutable `RuleThresholds` object to the rule
generator. It never edits production constants.

After reviewing the CSV and the underlying fixtures:

1. Select a small number of candidate threshold sets.
2. Inspect the events and alert reasons associated with those candidates.
3. Update the defaults in `app/ml/rules.py` deliberately.
4. Run the complete test suite and fixture inspection tools.
5. Re-run calibration and compare alert volume before deployment.

Keep the default intent-score and event-confidence gates unchanged unless they
are calibrated separately with similarly reviewed evidence.
