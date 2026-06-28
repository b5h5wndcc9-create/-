from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import one_click_predict


class TeamPlayerContextSummaryTests(unittest.TestCase):
    def test_summary_keeps_team_and_player_blocks(self) -> None:
        context = {
            "match": {
                "worldcup_team_data": {"status": "loaded"},
                "xhs_player_data_status": {"status": "refreshed", "applied": True},
            },
            "home": {
                "standings": {"group": "A", "points": 6},
                "shooters": [{"player": "A", "goals": 2}],
                "assists": [{"player": "B", "assists": 1}],
                "xhs_player_profiles": [{"short_name": "A"}],
            },
            "away": {"standings": {"group": "A", "points": 3}},
        }

        summary = one_click_predict.team_player_context_summary(context)

        self.assertEqual(summary["worldcup_team_data"]["status"], "loaded")
        self.assertEqual(summary["xhs_player_data_status"]["status"], "refreshed")
        self.assertEqual(summary["home"]["standings"]["points"], 6)
        self.assertEqual(summary["home"]["shooters"][0]["player"], "A")
        self.assertEqual(summary["away"]["assists"], [])

    def test_pre_match_stats_exclude_prediction_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = root / "ledger.json"
            cache = root / "cache"
            cache.mkdir()
            ledger.write_text(
                json.dumps(
                    {
                        "matches": [
                            {
                                "fixture_id": 1,
                                "local_date": "2026-06-25",
                                "home": "Paraguay",
                                "away": "Australia",
                                "home_goals": 0,
                                "away_goals": 0,
                            },
                            {
                                "fixture_id": 2,
                                "local_date": "2026-06-26",
                                "home": "Paraguay",
                                "away": "Australia",
                                "home_goals": 9,
                                "away_goals": 9,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (cache / "api_football_fixtures_statistics_fixture_1.json").write_text(
                json.dumps(
                    {
                        "response": [
                            {
                                "team": {"name": "Paraguay"},
                                "statistics": [
                                    {"type": "Ball Possession", "value": "44%"},
                                    {"type": "Total Shots", "value": 7},
                                ],
                            },
                            {
                                "team": {"name": "Australia"},
                                "statistics": [{"type": "Total Shots", "value": 12}],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (cache / "api_football_fixtures_statistics_fixture_2.json").write_text(
                json.dumps(
                    {
                        "response": [
                            {
                                "team": {"name": "Paraguay"},
                                "statistics": [{"type": "Total Shots", "value": 99}],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            context = one_click_predict.load_pre_match_team_stats(
                "Paraguay", "Australia", "2026-06-26", ledger_path=ledger, cache_dir=cache
            )

        stats = context["match"]["pre_match_team_stats"]
        self.assertEqual(stats["home"]["fixture_id"], 1)
        self.assertEqual(stats["home"]["stats"]["total_shots"], 7)
        self.assertEqual(stats["away"]["stats"]["total_shots"], 12)


if __name__ == "__main__":
    unittest.main()
