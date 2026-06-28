from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import lineup_probabilities


class LineupProbabilityTests(unittest.TestCase):
    def test_confirmed_starter_maps_to_one(self) -> None:
        projection = lineup_probabilities.build_lineup_projection(
            player_id=7,
            player_name="Example Starter",
            team="Belgium",
            role="FW",
            status="confirmed_starter",
            source="test",
            captured_at="2026-06-24T10:00:00+00:00",
            source_confidence=1.0,
            snapshot_captured_at="2026-06-24T10:00:00+00:00",
        )
        self.assertIsNotNone(projection)
        self.assertEqual(projection.start_probability, 1.0)
        self.assertEqual(projection.availability_probability, 1.0)

    def test_start_probability_exceeds_availability(self) -> None:
        projection = lineup_probabilities.build_lineup_projection(
            player_name="Bad Probability",
            team="Belgium",
            status="available",
            availability_probability=0.6,
            start_probability=0.9,
            source="test",
            captured_at="2026-06-24T10:00:00+00:00",
            snapshot_captured_at="2026-06-24T10:00:00+00:00",
        )
        self.assertIsNotNone(projection)
        self.assertEqual(projection.availability_probability, 0.6)
        self.assertIsNone(projection.start_probability)
        self.assertTrue(
            any(
                evidence.source == "schema_validation"
                and evidence.invalid_reason == "start_probability_exceeds_availability_probability"
                for evidence in projection.evidence
            )
        )

    def test_out_maps_to_zero(self) -> None:
        projection = lineup_probabilities.build_lineup_projection(
            player_name="Unavailable Player",
            team="Iran",
            status="out",
            source="test",
            snapshot_captured_at="2026-06-24T10:00:00+00:00",
        )
        self.assertIsNotNone(projection)
        self.assertEqual(projection.start_probability, 0.0)
        self.assertEqual(projection.availability_probability, 0.0)

    def test_out_or_suspended_forces_zero_probabilities(self) -> None:
        for status in ("out", "suspended"):
            projection = lineup_probabilities.build_lineup_projection(
                player_name=f"{status} Player",
                team="Iran",
                status=status,
                availability_probability=1.0,
                start_probability=1.0,
                source="test",
                snapshot_captured_at="2026-06-24T10:00:00+00:00",
            )
            self.assertIsNotNone(projection)
            self.assertEqual(projection.availability_probability, 0.0)
            self.assertEqual(projection.start_probability, 0.0)

    def test_data_as_of_after_captured_at_invalid(self) -> None:
        projection = lineup_probabilities.build_lineup_projection(
            player_name="Future Data",
            team="Belgium",
            status="available",
            source="test",
            captured_at="2026-06-24T10:00:00+00:00",
            snapshot_captured_at="2026-06-24T10:00:00+00:00",
            data_as_of="2026-06-24T10:01:00+00:00",
        )
        self.assertIsNotNone(projection)
        self.assertFalse(projection.evidence[0].valid)
        self.assertEqual(projection.evidence[0].invalid_reason, "data_as_of_after_captured_at")

    def test_unknown_status_does_not_guess_probability(self) -> None:
        projection = lineup_probabilities.build_lineup_projection(
            player_name="Unknown Player",
            team="Iran",
            status="managed_minutes",
            source="test",
            snapshot_captured_at="2026-06-24T10:00:00+00:00",
        )
        self.assertIsNotNone(projection)
        self.assertIsNone(projection.start_probability)
        self.assertIsNone(projection.availability_probability)


if __name__ == "__main__":
    unittest.main()
