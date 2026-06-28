from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import backtest_team_stats_shadow as shadow


def match(fid: int, kickoff: str, home: str, away: str, actual: str = "home_win") -> dict:
    return {
        "fixture_id": fid,
        "kickoff": kickoff,
        "home": home,
        "away": away,
        "evaluation": {
            "actual_outcome": actual,
            "calibrated": {"probabilities": {"home_win": 0.4, "draw": 0.3, "away_win": 0.3}},
        },
    }


class TeamStatsShadowTests(unittest.TestCase):
    def test_same_kickoff_bucket_does_not_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            for fid, home, away in [(1, "A", "B"), (2, "A", "C"), (3, "A", "B")]:
                (cache / f"api_football_fixtures_statistics_fixture_{fid}.json").write_text(
                    json.dumps(
                        {
                            "response": [
                                {"team": {"name": home}, "statistics": [{"type": "Total Shots", "value": 10}]},
                                {"team": {"name": away}, "statistics": [{"type": "Total Shots", "value": 5}]},
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
            ledger = {
                "matches": [
                    match(1, "2026-06-20T10:00:00+00:00", "A", "B"),
                    match(2, "2026-06-21T10:00:00+00:00", "A", "C"),
                    match(3, "2026-06-21T10:00:00+00:00", "A", "B"),
                ]
            }

            rows, skipped, _sources = shadow.chronological_rows(ledger, cache)

        self.assertEqual([row["fixture_id"] for row in rows], [3])
        self.assertIn({"fixture_id": 2, "reason": "missing_prior_team_stats"}, skipped)

    def test_xhs_stats_fill_missing_api_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            ledger = {
                "matches": [
                    match(1, "2026-06-20T10:00:00+00:00", "A", "B"),
                    match(2, "2026-06-21T10:00:00+00:00", "A", "B"),
                ]
            }
            xhs_payload = {
                "matches": [
                    {
                        "date": "2026-06-20",
                        "home": "A",
                        "away": "B",
                        "stats": {
                            "home": {"total_shots": 10, "shots_on_goal": 4},
                            "away": {"total_shots": 5, "shots_on_goal": 1},
                        },
                    }
                ]
            }

            rows, skipped, sources = shadow.chronological_rows(ledger, cache, xhs_payload)

        self.assertEqual([row["fixture_id"] for row in rows], [2])
        self.assertGreaterEqual(sources.get("xiaohongshu_match_detail", 0), 1)
        self.assertIn({"fixture_id": 1, "reason": "missing_prior_team_stats"}, skipped)


if __name__ == "__main__":
    unittest.main()
