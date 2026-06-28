# Replay Elo Research Policy

This research path is read-only and must not modify production prediction code,
frozen snapshots, model parameters, or tuning artifacts.

Allowed records must be `tier_a`, `included_probability`, `historical`, and
`feature_profile=replay_elo_only`. Current World Cup external validation,
schema v1 legacy snapshots, Tier B, Tier C, friendlies, quarantined records, and
records with missing field-level Elo provenance are excluded from this backtest.

`replay_elo_v1` is evaluated with strict walk-forward ordering: every evaluation
fixture can only use training records whose `kickoff_at` is earlier than the
evaluation fixture. Same-kickoff matches are excluded from the training side of
that fold.

Extra Elo channels in `backtest_replay_elo_research.py` are fixed research
comparators only. They are not tuned, not production candidates, and must not be
written to `best_params.json` or `configs/model_params*.json`.
