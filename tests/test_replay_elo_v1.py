from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import replay_elo_v1


def fixture(fid: str, kickoff: str, home: str, away: str, hg: int, ag: int) -> dict:
    return {
        "source_fixture_id": fid,
        "kickoff_at": kickoff,
        "home_team": home,
        "away_team": away,
        "home_goals": hg,
        "away_goals": ag,
    }


class ReplayEloV1Tests(unittest.TestCase):
    def test_second_match_uses_first_match_update(self) -> None:
        rows, _ = replay_elo_v1.attach_replay_elo(
            [
                fixture("one", "2024-01-01T12:00:00+00:00", "A", "B", 1, 0),
                fixture("two", "2024-01-02T12:00:00+00:00", "A", "C", 0, 0),
            ]
        )

        self.assertEqual(rows[0]["pre_match_features"]["elo"]["value"]["home_elo_pre_match"], 1500.0)
        self.assertGreater(rows[1]["pre_match_features"]["elo"]["value"]["home_elo_pre_match"], 1500.0)

    def test_same_kickoff_matches_do_not_affect_each_other_pre_match(self) -> None:
        rows, _ = replay_elo_v1.attach_replay_elo(
            [
                fixture("one", "2024-01-01T12:00:00+00:00", "A", "B", 1, 0),
                fixture("two", "2024-01-01T12:00:00+00:00", "A", "C", 0, 0),
            ]
        )

        self.assertEqual(rows[0]["pre_match_features"]["elo"]["value"]["home_elo_pre_match"], 1500.0)
        self.assertEqual(rows[1]["pre_match_features"]["elo"]["value"]["home_elo_pre_match"], 1500.0)

    def test_match_result_does_not_affect_own_pre_match_elo(self) -> None:
        rows, _ = replay_elo_v1.attach_replay_elo(
            [fixture("one", "2024-01-01T12:00:00+00:00", "A", "B", 9, 0)]
        )

        self.assertEqual(rows[0]["pre_match_features"]["elo"]["value"]["home_elo_pre_match"], 1500.0)
        self.assertEqual(rows[0]["pre_match_features"]["elo"]["value"]["away_elo_pre_match"], 1500.0)

    def test_future_fixture_never_enters_derived_from_fixture_ids(self) -> None:
        rows, _ = replay_elo_v1.attach_replay_elo(
            [
                fixture("one", "2024-01-01T12:00:00+00:00", "A", "B", 1, 0),
                fixture("two", "2024-01-02T12:00:00+00:00", "A", "C", 0, 0),
            ]
        )

        derived = rows[1]["pre_match_features"]["elo"]["derived_from_fixture_ids"]
        self.assertEqual(derived, [{"fixture_id": "one", "kickoff_at": "2024-01-01T12:00:00+00:00"}])

    def test_new_teams_initialize_to_default_and_are_audited(self) -> None:
        rows, audit = replay_elo_v1.attach_replay_elo(
            [fixture("one", "2024-01-01T12:00:00+00:00", "A", "B", 1, 0)]
        )

        self.assertEqual(rows[0]["pre_match_features"]["elo"]["value"]["initialized_teams"], ["A", "B"])
        self.assertEqual(audit["initial_elo"], 1500.0)
        self.assertEqual(audit["initialized_teams"], ["A", "B"])

    def test_replay_elo_v1_is_deterministic_and_not_world_football_elo(self) -> None:
        rows, _ = replay_elo_v1.attach_replay_elo(
            [fixture("one", "2024-01-01T12:00:00+00:00", "A", "B", 1, 0)]
        )
        elo = rows[0]["pre_match_features"]["elo"]

        self.assertEqual(elo["derivation"], "deterministic_replay")
        self.assertEqual(elo["value"]["rating_system"], "replay_elo_v1")
        self.assertEqual(elo["initialization"], "default_prior")
        self.assertIsNone(elo["data_as_of"])
        self.assertNotIn("World Football Elo", str(elo))


if __name__ == "__main__":
    unittest.main()
