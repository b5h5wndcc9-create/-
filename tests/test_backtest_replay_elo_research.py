from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import backtest_replay_elo_research as research
from historical_replay_contracts import normalize_replay_record
from replay_elo_v1 import attach_replay_elo


def fixture(fid: str, kickoff: str, home: str, away: str, hg: int, ag: int, competition_type: str = "nations_league") -> dict:
    return {
        "source_namespace": "unit",
        "source_fixture_id": fid,
        "fixture_id": fid,
        "kickoff_at": kickoff,
        "home_team": home,
        "away_team": away,
        "home_goals": hg,
        "away_goals": ag,
        "competition": "UEFA Nations League",
        "competition_type": competition_type,
        "neutral": False,
    }


def normalized_records() -> list[dict]:
    rows, _ = attach_replay_elo(
        [
            fixture("one", "2024-01-01T12:00:00+00:00", "A", "B", 1, 0),
            fixture("two", "2024-01-02T12:00:00+00:00", "C", "D", 0, 0),
            fixture("three", "2024-01-03T12:00:00+00:00", "A", "C", 0, 2),
        ]
    )
    output = []
    for row in rows:
        record = normalize_replay_record(
            {
                "source_namespace": row["source_namespace"],
                "source_fixture_id": row["source_fixture_id"],
                "fixture_id": row["fixture_id"],
                "kickoff_at": row["kickoff_at"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "competition": row["competition"],
                "competition_type": row["competition_type"],
                "neutral": row["neutral"],
                "feature_profile": "replay_elo_only",
                "eligible_model_families": ["elo_baseline_research"],
                "pre_match_features": row["pre_match_features"],
                "postmatch_labels": {"home_goals": row["home_goals"], "away_goals": row["away_goals"]},
            }
        )
        record["feature_profile"] = "replay_elo_only"
        output.append(record)
    return output


class ReplayEloResearchTests(unittest.TestCase):
    def test_filters_to_replay_elo_historical_probability_records(self) -> None:
        rows = normalized_records()
        rows.append({**rows[0], "record_id": "bad:profile", "feature_profile": "lineup_shadow"})
        rows.append({**rows[0], "record_id": "bad:tier", "tier": "tier_b"})
        rows.append({**rows[0], "record_id": "bad:wc", "current_world_cup": True})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index, row in enumerate(rows):
                (root / f"{index}.json").write_text(json.dumps(row), encoding="utf-8")

            loaded, exclusions = research.load_candidate_records(root)

        self.assertEqual([row["record_id"] for row in loaded], [row["record_id"] for row in rows[:3]])
        self.assertEqual(exclusions["not_replay_elo_only"], 1)
        self.assertEqual(exclusions["not_tier_a"], 1)
        self.assertEqual(exclusions["current_world_cup_excluded"], 1)

    def test_walk_forward_uses_strictly_earlier_training_records(self) -> None:
        folds = research.build_walk_forward_folds(normalized_records())

        self.assertEqual(len(folds), 2)
        for fold in folds:
            self.assertTrue(all(row["kickoff_at"] < fold["record"]["kickoff_at"] for row in fold["training_records"]))

    def test_prior_draw_rate_uses_training_records_only(self) -> None:
        rows = normalized_records()

        self.assertEqual(research.prior_draw_rate([rows[0]]), 0.15)
        self.assertEqual(research.prior_draw_rate(rows[:2]), 0.45)

    def test_probabilities_sum_to_one(self) -> None:
        rows = normalized_records()
        probabilities = research.predict_probabilities(rows[1], [rows[0]])

        self.assertAlmostEqual(sum(probabilities.values()), 1.0)
        self.assertEqual(set(probabilities), {"home", "draw", "away"})

    def test_extra_elo_channels_are_fixed_non_production_comparators(self) -> None:
        self.assertFalse(any(config["production_candidate"] for config in research.EXTRA_ELO_CHANNELS.values()))
        self.assertEqual(research.EXTRA_ELO_CHANNELS[research.MODEL_ELO_ONLY]["diff_multiplier"], 1.0)

    def test_small_sample_disables_bootstrap(self) -> None:
        self.assertEqual(research.bootstrap_summary([]), {"enabled": False, "reason": "sample_below_100"})

    def test_script_does_not_import_production_predictor_or_snapshot_writer(self) -> None:
        tree = ast.parse((SCRIPTS / "backtest_replay_elo_research.py").read_text(encoding="utf-8-sig"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        source = (SCRIPTS / "backtest_replay_elo_research.py").read_text(encoding="utf-8-sig")

        self.assertNotIn("worldcup_predictor", imported)
        self.assertNotIn("prediction_snapshots", imported)
        self.assertNotIn("expected_goals", source)
        self.assertNotIn("best_params.json", source)


if __name__ == "__main__":
    unittest.main()
