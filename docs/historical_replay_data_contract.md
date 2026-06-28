# Historical Replay Data Contract

Phase 1.1 defines the local historical replay data contract and importer. It does not call the production predictor, tune parameters, write immutable prediction snapshots, or download data.

## Record Identity

- `source_namespace`: provider or local namespace.
- `source_fixture_id`: fixture id unique inside that namespace.
- `record_id`: readable stable id in the form `<source_namespace>:<source_fixture_id>`.
- `record_fingerprint_sha256`: SHA-256 fingerprint of source identity, used for filesystem-safe filenames.

## Required Core Fields

- `schema_version`: integer, written as `1`.
- `kickoff_at`: timezone-aware ISO-8601 kickoff timestamp.
- `home_team` / `away_team`: source team names.
- `home_code` / `away_code`: optional canonical team codes.
- `neutral`: optional boolean.
- `captured_at`: optional source snapshot capture timestamp.
- `retrieved_at`: local retrieval audit timestamp only. It never proves pre-match availability.
- `data_as_of`: optional root audit timestamp. Tier A is proven by field-level provenance, not this root field alone.

## Field-Level Pre-Match Provenance

Every non-empty `pre_match_features` field must be a wrapper:

```json
{
  "value": {},
  "source": "string",
  "source_url": "string | null",
  "source_captured_at": "timezone-aware ISO-8601 | null",
  "data_as_of": "timezone-aware ISO-8601 | null",
  "derivation": "source_snapshot | deterministic_replay | manual_verified",
  "derived_from_fixture_ids": []
}
```

This applies at minimum to:

- `elo`
- `odds`
- `recent_xg`
- `lineup_projection`
- `injuries`

Derivation rules:

- `source_snapshot`: `source_captured_at` is required and must be `<= kickoff_at`.
- `deterministic_replay`: field `data_as_of` is required and must be `<= kickoff_at`; every item in `derived_from_fixture_ids` with a `kickoff_at` must be strictly before the current fixture kickoff.
- `manual_verified`: `source_url`, `source_captured_at`, and field `data_as_of` are all required.

Forbidden in `pre_match_features`:

- actual lineups
- minutes
- postmatch xG
- events
- final score
- final or closing odds
- any future-derived fixture result

These belong in `postmatch_labels` when needed for labels or player-impact research.

## Postmatch Labels

`postmatch_labels` may contain:

- `home_goals`
- `away_goals`
- `home_xg`
- `away_xg`
- `actual_lineups`
- `minutes`
- `events`

Tier C records are never eligible for probability scoring, probability training, parameter research, or production promotion.

## Tiers

- `tier_a`: all non-empty pre-match features have field-level proof that they were available no later than kickoff.
- `tier_b`: source and kickoff may be known, but proof is insufficient for probability scoring or training.
- `tier_c`: postmatch labels only.
- `quarantined`: invalid timing, missing timezone, postmatch data in pre-match fields, final odds in pre-match fields, source conflicts, or future-derived inputs.

## Inclusion Status

- `included_probability`: historical Tier A only.
- `external_only`: current World Cup frozen snapshot external validation only.
- `research_only`: Tier B, Tier C, or current World Cup replay in Phase 1.1.
- `quarantined`: timing/source/provenance violations.
- `excluded`: explicit business exclusion for otherwise parseable data.

## Validation Scope

- `historical`: historical Tier A replay records.
- `external_verified`: current World Cup external records backed by schema v2 snapshot with `stage_validation.status == "valid"`.
- `external_legacy_unverified`: current World Cup external records backed by schema v1 snapshot or missing `stage_validation`.
- `research_only`: Tier B, Tier C, or Phase 1.1 current World Cup replay records.
- `quarantined`: invalid records.

## Eligibility Fields

Each normalized record includes:

```json
{
  "eligible_for_probability_scoring": false,
  "eligible_for_probability_training": false,
  "eligible_for_parameter_research": false,
  "eligible_for_production_promotion": false,
  "eligible_for_player_impact_research": false,
  "eligible_for_window_comparison": false,
  "validation_scope": "historical | external_verified | external_legacy_unverified | research_only | quarantined"
}
```

Phase 1.1 never enables parameter research or production promotion. Phase 2 must add strict walk-forward controls before any research promotion.

## Phase 3 Baseline Elo

`replay_elo_v1` is allowed as a deterministic internal baseline feature when it is built only from earlier completed fixtures. It must use:

- `source: "internal_replay_elo_v1"`
- `derivation: "deterministic_replay"`
- `rating_system: "replay_elo_v1"`

It is not World Football Elo, API-Football Elo, or any provider official rating. A Tier A record with only `replay_elo_v1` is eligible only for baseline historical replay research, not production promotion.

## Current World Cup Rules

- A current World Cup fixture with a frozen snapshot is `current_world_cup_external`.
- Schema v2 plus valid `stage_validation` is `external_verified` and can enter window comparison.
- Schema v1 or missing `stage_validation` is `external_legacy_unverified` and cannot enter T-window comparison.
- The same record cannot be both `current_world_cup_external` and `current_world_cup_replay`.
- Current World Cup replay records keep all probability and training eligibility disabled in Phase 1.1.

## Importer

The importer accepts only local JSON or JSONL files:

```powershell
python scripts/import_historical_replay.py `
  --input <local_json_or_jsonl_file> `
  --source-namespace <name> `
  --output data/historical_replay/normalized `
  --quarantine-output data/historical_replay/quarantined `
  --manifest-output data/historical_replay/manifests `
  --pretty
```

The importer writes one JSON file per record and a SHA-256 manifest. It refuses to overwrite an existing `source_namespace + source_fixture_id` record. Filenames use `record_fingerprint_sha256` so the readable `record_id` can safely contain `:`.
