import copy
import sys
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_xhs_match_cards as cards
import one_click_predict
from xhs_publish_safety import (
    DISCLAIMER_LINES,
    PROHIBITED_OUTPUT_TERMS,
    publication_copy,
    publish_level,
)


class XhsPublishSafetyTests(unittest.TestCase):
    def setUp(self):
        self.prediction = {
            "blended_probabilities": {"home_win": "40%", "draw": "35%", "away_win": "25%"},
            "calibrated_probabilities": {"home_win": "41%", "draw": "34%", "away_win": "25%"},
            "probabilities": {"home_win": "42%", "draw": "33%", "away_win": "25%"},
            "expected_goals": {"home": 1.35, "away": 1.02},
            "top_scores": [
                {"score": "1-1", "probability": "12%"},
                {"score": "1-0", "probability": "11%"},
                {"score": "0-1", "probability": "10%"},
            ],
            "data_quality": {
                "confidence_grade": "C",
                "recent_xg_status": "missing",
                "lineup_status": "unconfirmed",
                "params_status": "loaded",
            },
        }

    def test_publish_level_mapping(self):
        self.assertEqual(publish_level("A"), "normal")
        self.assertEqual(publish_level("B"), "normal")
        self.assertEqual(publish_level("C"), "caution")
        self.assertEqual(publish_level("D"), "safe_only")

    def test_c_and_d_copy_is_automatically_downgraded(self):
        caution, _ = publication_copy("caution", "主队", "40%")
        safe_only, _ = publication_copy("safe_only", "主队", "40%")
        self.assertIn("模型倾向", caution)
        self.assertIn("结论需保守", caution)
        self.assertNotIn("主队", safe_only)
        self.assertIn("关键数据缺失", safe_only)

    def test_caption_is_safe_and_preserves_probability_and_scores(self):
        caption = cards.build_caption(self.prediction, "主队", "客队")
        self.assertIn("主胜 40% / 平局 35% / 客胜 25%", caption)
        self.assertIn("1-1(12%)", caption)
        self.assertIn("publish_level=caution", caption)
        for line in DISCLAIMER_LINES:
            self.assertIn(line, caption)
        self.assertFalse([term for term in PROHIBITED_OUTPUT_TERMS if term in caption])

    def test_d_grade_caption_does_not_publish_team_tendency(self):
        prediction = copy.deepcopy(self.prediction)
        prediction["data_quality"]["confidence_grade"] = "D"
        caption = cards.build_caption(prediction, "主队", "客队")
        self.assertIn("publish_level=safe_only", caption)
        self.assertIn("不输出强倾向", caption)
        self.assertNotIn("模型倾向：主队", caption)

    def test_one_click_note_applies_c_and_d_policy(self):
        for grade, level in (("C", "caution"), ("D", "safe_only")):
            prediction = copy.deepcopy(self.prediction)
            prediction["data_quality"]["confidence_grade"] = grade
            note = one_click_predict.build_xhs_note(
                "主队",
                "客队",
                prediction,
                {},
                Path("news_report.md"),
                None,
                None,
            )
            self.assertIn(level, note)
            self.assertFalse([term for term in PROHIBITED_OUTPUT_TERMS if term in note])
            if grade == "D":
                self.assertNotIn("模型倾向：主队", note)


if __name__ == "__main__":
    unittest.main()
