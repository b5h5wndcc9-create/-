# Historical Replay Split Policy

Phase 2 builds chronological research manifests from local replay records only. It does not run predictions, tune parameters, read production snapshots, or promote model changes.

## Inputs

Allowed input directories:

- `data/historical_replay/normalized/`
- `data/historical_replay/quarantined/`
- `data/historical_replay/manifests/`

The audit CLI reads replay record JSON files from `normalized` and `quarantined`. Existing production prediction artifacts, immutable snapshots, postmatch ledgers, and `best_params.json` are out of scope.

## Candidate Gate

A record can enter Phase 2 historical splits only when all conditions hold:

- `tier == "tier_a"`
- `inclusion_status == "included_probability"`
- `validation_scope == "historical"`
- `eligible_for_probability_scoring == true`
- `eligible_for_probability_training == true`
- `kickoff_at` is timezone-aware ISO-8601
- every non-empty `pre_match_features` field has valid field-level provenance
- `quarantine_reasons` is empty

Excluded from all historical splits:

- `current_world_cup_external`
- `current_world_cup_replay`
- `external_verified`
- `external_legacy_unverified`
- `research_only`
- `quarantined`
- `tier_b`
- `tier_c`
- any field with `data_as_of > kickoff_at`
- any `derived_from_fixture_ids` item at or after the current fixture kickoff

Current World Cup external records may be counted in external audit totals, but never in historical split, walk-forward, or dataset-gate counts.

## Split Rules

`build_replay_splits(records, config)` sorts only by `kickoff_at` ascending, then `record_id` for stable ordering. It never randomizes.

Default split ratios:

- `historical_train`: earliest 70%
- `historical_validation`: next 15%
- `historical_holdout`: latest 15%

Rows with the same `kickoff_at` are grouped and assigned to the same split. If fewer than three kickoff groups are available, the manifest status is `insufficient_sample` and no forced split is produced.

Each split row preserves:

- `record_id`
- `fixture_id`
- `kickoff_at`
- `competition_type`
- `source_namespace`
- `eligibility_reasons`

## Walk-Forward Folds

`assign_walk_forward_folds(records, config)` emits research folds only. It does not connect to any model.

For each evaluation record:

- training candidates must have `kickoff_at < evaluation_kickoff_at`
- the evaluation record is excluded from its own training IDs
- first records with no prior history are marked `eligible=false`
- `feature_cutoff_at` equals the evaluation kickoff

## Dataset Gates

`historical_research_eligible` is true when Tier A unique fixtures are at least 100.

`historical_promotion_eligible` is true only when all conditions hold:

- Tier A unique fixtures are at least 300
- at least 3 competition types are covered
- historical validation unique fixtures are at least 60
- historical holdout unique fixtures are at least 60

Passing a gate only writes audit metadata. It does not modify production parameters or trigger tuning.

## Output Files

The audit CLI writes only versioned artifacts:

- `data/historical_replay/manifests/historical_replay_split_manifest_v1.<run_id>.json`
- `data/historical_replay/manifests/historical_replay_walk_forward_v1.<run_id>.json`
- `data/historical_replay/reports/historical_replay_audit_report_v1.<run_id>.json`

If `--run-id` is omitted, the CLI uses `YYYYMMDDTHHMMSSZ`. Existing files for the same run id are not overwritten unless `--overwrite` is passed.

Each artifact records `run_id`, `created_at`, `script_version`, `git_commit`, `git_dirty`, `input_file_hashes`, `split_config`, and `candidate_pool_fingerprint_sha256`.
