# Historical Replay Elo Policy

`replay_elo_v1` is an internal deterministic replay feature. It is not World Football Elo and does not use current provider ratings.

## Formula

For each completed match, before applying the match result:

```text
expected_home = 1 / (1 + 10 ** ((away_elo_pre - (home_elo_pre + home_advantage_points)) / 400))
actual_home = 1.0 for home win, 0.5 for draw, 0.0 for away win
delta = k_factor * (actual_home - expected_home)
home_elo_post = home_elo_pre + delta
away_elo_post = away_elo_pre - delta
```

Defaults:

- initial team Elo: `1500.0`
- `k_factor`: `20.0`
- `home_advantage_points`: `0.0`

## Ordering

- Fixtures are processed by timezone-aware `kickoff_at` ascending.
- Matches with the same `kickoff_at` are one batch.
- A batch first receives all pre-match Elo values, then all match results update ratings.
- Same-kickoff matches cannot influence one another.
- A match result never influences its own pre-match Elo.

## Provenance

The Elo feature is written as:

```json
{
  "value": {
    "home_elo_pre_match": 1500.0,
    "away_elo_pre_match": 1500.0,
    "rating_system": "replay_elo_v1",
    "k_factor": 20.0,
    "home_advantage_points": 0.0
  },
  "source": "internal_replay_elo_v1",
  "source_url": null,
  "source_captured_at": null,
  "data_as_of": "last prior included kickoff, or 1900-01-01T00:00:00+00:00 for first appearance",
  "derivation": "deterministic_replay",
  "derived_from_fixture_ids": []
}
```

`derived_from_fixture_ids` contains only earlier kickoff fixtures. Current 2026 World Cup fixtures are excluded from the pilot importer.

## Tier A Meaning

For Phase 3, Tier A means the record has complete fixture identity, timezone-aware kickoff, completed score labels, and deterministic `replay_elo_v1` provenance. It does not imply historical odds, lineups, injuries, or xG coverage.
