from __future__ import annotations

import copy
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import one_click_predict
import predict_today_matches
import trusted_news


NOW = datetime(2026, 6, 22, 12, 0, tzinfo=timezone.utc)


def evidence(source: str, title: str = "France player ruled out with injury", *, hours_old: int = 1) -> dict:
    return {
        "title": title,
        "source": source,
        "published": (NOW - timedelta(hours=hours_old)).isoformat(),
        "link": "https://example.test/report",
        "summary": title,
        "query": "France injuries",
        "labels": ["injury"],
    }


class TrustedNewsTests(unittest.TestCase):
    def test_official_source_confirms_fresh_event(self) -> None:
        events = trusted_news.build_team_events("France", [evidence("FIFA")], now=NOW)
        self.assertEqual(events[0]["source_tier"], "official")
        self.assertEqual(events[0]["verification_status"], "confirmed")

    def test_two_independent_mainstream_sources_confirm(self) -> None:
        rows = [evidence("Reuters"), evidence("BBC Sport")]
        events = trusted_news.build_team_events("France", rows, now=NOW)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["independent_source_count"], 2)
        self.assertEqual(events[0]["verification_status"], "confirmed")

    def test_duplicate_same_source_is_not_independent_confirmation(self) -> None:
        rows = [evidence("Reuters"), evidence("Reuters")]
        events = trusted_news.build_team_events("France", rows, now=NOW)
        self.assertEqual(events[0]["article_count"], 2)
        self.assertEqual(events[0]["independent_source_count"], 1)
        self.assertEqual(events[0]["verification_status"], "probable")

    def test_unknown_source_remains_unverified(self) -> None:
        events = trusted_news.build_team_events("France", [evidence("Football Rumours Daily")], now=NOW)
        self.assertEqual(events[0]["source_tier"], "unknown")
        self.assertEqual(events[0]["verification_status"], "unverified")

    def test_trusted_sources_are_prioritized_before_unknown_sources(self) -> None:
        class Row:
            def __init__(self, source: str) -> None:
                self.source = source
                self.published = NOW.isoformat()

        ordered = trusted_news.prioritize_articles([Row("Rumour Blog"), Row("BBC Sport"), Row("FIFA")])
        self.assertEqual([row.source for row in ordered], ["FIFA", "BBC Sport", "Rumour Blog"])

    def test_stale_trusted_source_does_not_confirm(self) -> None:
        events = trusted_news.build_team_events("France", [evidence("Reuters", hours_old=96)], now=NOW)
        self.assertTrue(events[0]["stale"])
        self.assertEqual(events[0]["verification_status"], "stale")

    def test_review_only_zeros_model_facing_news_fields(self) -> None:
        context = {
            "match": {"trusted_news": {"status": "available"}},
            "home": {
                "elo_delta": -12,
                "xg_delta": -0.1,
                "xg_multiplier": 0.9,
                "absences": [{"player": "A"}],
                "motivation_status": "must_win",
                "playstyle": "high_press",
            },
            "away": {"elo_delta": -3, "xg_delta": -0.02},
        }
        updated = one_click_predict.apply_news_impact_mode(context, "review-only")
        for side in ("home", "away"):
            self.assertEqual(updated[side]["elo_delta"], 0)
            self.assertEqual(updated[side]["xg_delta"], 0)
            self.assertEqual(updated[side]["xg_multiplier"], 1.0)
            self.assertEqual(updated[side]["absences"], [])

    def test_legacy_conservative_mode_is_shadow_only(self) -> None:
        context = {
            "match": {},
            "home": {"elo_delta": -12, "xg_delta": -0.1, "absences": [{"player": "A"}]},
            "away": {"elo_delta": -3, "xg_delta": -0.02},
        }
        updated = one_click_predict.apply_news_impact_mode(context, "conservative")
        self.assertEqual(updated["match"]["news_impact_effective_mode"], "shadow-only")
        self.assertTrue(updated["match"]["legacy_conservative_requested"])
        for side in ("home", "away"):
            self.assertEqual(updated[side]["elo_delta"], 0)
            self.assertEqual(updated[side]["xg_delta"], 0)
            self.assertEqual(updated[side]["absences"], [])

    def test_risk_gate_only_changes_publication_metadata(self) -> None:
        result = {
            "expected_goals": {"home": 1.7, "away": 0.8},
            "raw_probabilities": {"home_win": "55%", "draw": "27%", "away_win": "18%"},
            "calibrated_probabilities": {"home_win": "53%", "draw": "28%", "away_win": "19%"},
            "blended_probabilities": {"home_win": "51%", "draw": "28%", "away_win": "21%"},
            "data_quality": {"publication_status": "publishable", "publication_reasons": []},
            "publication_status": "publishable",
            "publication_reasons": [],
        }
        numerical_before = copy.deepcopy({key: result[key] for key in (
            "expected_goals", "raw_probabilities", "calibrated_probabilities", "blended_probabilities"
        )})
        context = {"match": {"trusted_news": {
            "status": "available",
            "counts": {"confirmed_high_impact": 1, "probable_high_impact": 0},
            "home": {"numeric_shadow": {"elo_delta": -3, "applied_to_model": False}},
            "away": {"numeric_shadow": {"elo_delta": 0, "applied_to_model": False}},
            "applied_to_model": False,
            "model_weight": 0.0,
        }}}
        updated = one_click_predict.apply_trusted_news_publication_gate(result, context)
        numerical_after = {key: updated[key] for key in numerical_before}
        self.assertEqual(numerical_before, numerical_after)
        self.assertEqual(updated["publication_status"], "review_required")
        self.assertIn("confirmed_trusted_news_event", updated["publication_reasons"])
        self.assertFalse(updated["news_impact_shadow"]["applied_to_model"])

    def test_daily_report_attention_surfaces_confirmed_trusted_event(self) -> None:
        output = {"trusted_news": {"counts": {"confirmed_high_impact": 1}}}
        self.assertEqual(
            predict_today_matches.trusted_news_attention_text(output),
            "可信来源已确认高影响新闻事件。",
        )


if __name__ == "__main__":
    unittest.main()
