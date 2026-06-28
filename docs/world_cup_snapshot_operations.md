# World Cup Snapshot Operations

This workflow is read-only for model artifacts. It checks whether pre-match
snapshots exist and whether completed matches can be evaluated from frozen
production predictions.

## Daily commands

```powershell
.venv-deepseek-gateway\Scripts\python.exe scripts/audit_snapshot_coverage.py --pretty
.venv-deepseek-gateway\Scripts\python.exe scripts/generate_production_validation_report.py --pretty
```

Reports are written under:

```text
data/production_validation/reports/
```

Each run gets a unique `run_id`. Reusing an existing `run_id` fails instead of
overwriting a report.

## Snapshot coverage

`snapshot_coverage_v1.<run_id>.json` answers whether each fixture has
`t_minus_1`, `t_minus_75`, and `t_minus_15` snapshots.

Stage status values:

```text
valid | missing | invalid | excluded
```

Validation scope:

```text
external_verified          schema v2 with stage_validation.status == valid
external_legacy_unverified schema v1 usable as legacy evidence only
unavailable                no usable snapshot
```

Schema v1 snapshots do not prove that a fixture was captured inside a verified
T-1, T-75, or T-15 window.

## Production validation

`production_validation_v1.<run_id>.json` groups completed fixtures into:

```text
external_verified
external_legacy_unverified
excluded_or_invalid
missing_snapshot
```

Metrics are fixture-level and use persisted probabilities from the snapshot.
The script never regenerates predictions.

Stage comparison is allowed only when the same fixture has at least two
schema-v2 valid, non-excluded stage snapshots. Schema v1 never enters stage
comparison.

## Guardrails

- Do not backfill or overwrite past prediction snapshots.
- Do not write postmatch data into pre-match snapshots.
- Do not run prediction, tuning, or parameter promotion from these reports.
- Do not modify `best_params.json` or model configuration from this workflow.
