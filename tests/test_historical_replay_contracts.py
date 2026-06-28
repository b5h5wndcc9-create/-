from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import historical_replay_contracts as contracts
import import_historical_replay


def feature(
    value=None,
    *,
    source="unit-test",
    source_url="https://example.test/source",
    source_captured_at="2026-06-21T09:00:00+00:00",
    data_as_of="2026-06-21T09:00:00+00:00",
    derivation="source_snapshot",
    derived_from_fixture_ids=None,
):
    return {
        "value": value if value is not None else {},
        "source": source,
        "source_url": source_url,
        "source_captured_at": source_captured_at,
        "data_as_of": data_as_of,
        "derivation": derivation,
        "derived_from_fixture_ids": derived_from_fixture_ids or [],
    }


def deterministic_feature(value=None, *, data_as_of="2026-06-21T09:00:00+00:00", derived_from_fixture_ids=None):
    return feature(
        value=value if value is not None else {"home": 1700, "away": 1650},
        source_captured_at=None,
        data_as_of=data_as_of,
        derivation="deterministic_replay",
        derived_from_fixture_ids=derived_from_fixture_ids
        if derived_from_fixture_ids is not None
        else [{"fixture_id": "prior-1", "kickoff_at": "2026-06-20T12:00:00+00:00"}],
    )


def base_record(**overrides):
    record = {
        "source_namespace": "local",
        "source_fixture_id": "fixture-1",
        "kickoff_at": "2026-06-21T12:00:00+00:00",
        "home_team": "A",
        "away_team": "B",
        "pre_match_features": {"elo": deterministic_feature()},
        "postmatch_labels": {},
    }
    record.update(overrides)
    return record


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HistoricalReplayContractTests(unittest.TestCase):
    def test_naive_kickoff_is_quarantined(self) -> None:
        audit = contracts.validate_replay_record(base_record(kickoff_at="2026-06-21T12:00:00"))

        self.assertTrue(audit["quarantined"])
        self.assertEqual(audit["tier"], "quarantined")
        self.assertIn("kickoff_at_missing_timezone_or_invalid", audit["quarantine_reasons"])

    def test_data_as_of_after_kickoff_is_quarantined(self) -> None:
        audit = contracts.validate_replay_record(
            base_record(pre_match_features={"elo": deterministic_feature(data_as_of="2026-06-21T13:00:00+00:00")})
        )

        self.assertTrue(audit["quarantined"])
        self.assertIn("elo_data_as_of_after_kickoff", audit["quarantine_reasons"])

    def test_retrieved_at_cannot_substitute_for_data_as_of(self) -> None:
        record = base_record(
            retrieved_at="2026-06-21T09:00:00+00:00",
            pre_match_features={"elo": {"value": {"home": 1700}, "derivation": "deterministic_replay"}},
        )

        audit = contracts.validate_replay_record(record)

        self.assertTrue(audit["quarantined"])
        self.assertIn("elo_data_as_of_required", audit["quarantine_reasons"])

    def test_actual_lineups_in_pre_match_features_are_quarantined(self) -> None:
        audit = contracts.validate_replay_record(
            base_record(pre_match_features={"actual_lineups": feature({"home": ["Player"]})})
        )

        self.assertTrue(audit["quarantined"])
        self.assertIn("postmatch_field_in_pre_match_features", audit["quarantine_reasons"])

    def test_final_odds_in_pre_match_features_are_quarantined(self) -> None:
        audit = contracts.validate_replay_record(
            base_record(pre_match_features={"odds": feature({"snapshot_type": "closing", "home": 1.7})})
        )

        self.assertTrue(audit["quarantined"])
        self.assertIn("final_odds_in_pre_match_features", audit["quarantine_reasons"])

    def test_current_world_cup_external_scores_but_never_trains_or_researches(self) -> None:
        normalized = contracts.normalize_replay_record(
            base_record(
                current_world_cup=True,
                has_frozen_snapshot=True,
                competition="FIFA World Cup",
                season=2026,
                frozen_snapshot={"schema_version": 2, "stage_validation": {"status": "valid"}},
            )
        )

        self.assertEqual(normalized["replay_classification"], "current_world_cup_external")
        self.assertTrue(normalized["eligible_for_probability_scoring"])
        self.assertFalse(normalized["eligible_for_probability_training"])
        self.assertFalse(normalized["eligible_for_parameter_research"])
        self.assertFalse(normalized["eligible_for_production_promotion"])
        self.assertEqual(normalized["inclusion_status"], "external_only")

    def test_schema_v1_frozen_snapshot_is_legacy_unverified_and_not_window_comparable(self) -> None:
        normalized = contracts.normalize_replay_record(
            base_record(current_world_cup=True, has_frozen_snapshot=True, frozen_snapshot={"schema_version": 1})
        )

        self.assertEqual(normalized["validation_scope"], "external_legacy_unverified")
        self.assertTrue(normalized["eligible_for_probability_scoring"])
        self.assertFalse(normalized["eligible_for_window_comparison"])

    def test_schema_v2_valid_frozen_snapshot_is_verified_and_window_comparable(self) -> None:
        normalized = contracts.normalize_replay_record(
            base_record(
                current_world_cup=True,
                has_frozen_snapshot=True,
                frozen_snapshot={"schema_version": 2, "stage_validation": {"status": "valid"}},
            )
        )

        self.assertEqual(normalized["validation_scope"], "external_verified")
        self.assertTrue(normalized["eligible_for_probability_scoring"])
        self.assertTrue(normalized["eligible_for_window_comparison"])

    def test_elo_with_deterministic_replay_provenance_can_enter_tier_a(self) -> None:
        normalized = contracts.normalize_replay_record(
            base_record(pre_match_features={"elo": deterministic_feature()})
        )

        self.assertEqual(normalized["tier"], "tier_a")
        self.assertEqual(normalized["validation_scope"], "historical")
        self.assertEqual(normalized["inclusion_status"], "included_probability")
        self.assertTrue(normalized["eligible_for_probability_scoring"])
        self.assertTrue(normalized["eligible_for_probability_training"])
        self.assertFalse(normalized["eligible_for_parameter_research"])

    def test_odds_missing_source_captured_at_cannot_enter_tier_a(self) -> None:
        normalized = contracts.normalize_replay_record(
            base_record(pre_match_features={"odds": feature({"home": 2.0}, source_captured_at=None)})
        )

        self.assertEqual(normalized["tier"], "quarantined")
        self.assertIn("odds_source_captured_at_required", normalized["quarantine_reasons"])

    def test_recent_xg_future_derived_fixture_is_quarantined(self) -> None:
        normalized = contracts.normalize_replay_record(
            base_record(
                pre_match_features={
                    "recent_xg": deterministic_feature(
                        {"home_for": 1.5},
                        derived_from_fixture_ids=[
                            {"fixture_id": "future-1", "kickoff_at": "2026-06-21T12:00:00+00:00"}
                        ],
                    )
                }
            )
        )

        self.assertEqual(normalized["tier"], "quarantined")
        self.assertIn("recent_xg_derived_fixture_0_not_before_current_kickoff", normalized["quarantine_reasons"])

    def test_field_source_captured_after_kickoff_quarantines_even_with_valid_root_data_as_of(self) -> None:
        normalized = contracts.normalize_replay_record(
            base_record(
                data_as_of="2026-06-21T09:00:00+00:00",
                pre_match_features={"elo": feature({"home": 1700}, source_captured_at="2026-06-21T13:00:00+00:00")},
            )
        )

        self.assertEqual(normalized["tier"], "quarantined")
        self.assertIn("elo_source_captured_at_after_kickoff", normalized["quarantine_reasons"])

    def test_tier_b_and_tier_c_are_research_only(self) -> None:
        tier_b = contracts.normalize_replay_record(base_record(pre_match_features={}, postmatch_labels={}))
        tier_c = contracts.normalize_replay_record(
            base_record(pre_match_features={}, postmatch_labels={"home_goals": 1, "away_goals": 0})
        )

        for row in (tier_b, tier_c):
            self.assertEqual(row["inclusion_status"], "research_only")
            self.assertEqual(row["validation_scope"], "research_only")
            self.assertFalse(row["eligible_for_probability_scoring"])
            self.assertFalse(row["eligible_for_probability_training"])
            self.assertFalse(row["eligible_for_parameter_research"])

    def test_record_id_is_readable_and_fingerprint_changes_with_source_identity(self) -> None:
        first = contracts.normalize_replay_record(base_record(source_namespace="ns-a", source_fixture_id="fixture-1"))
        second = contracts.normalize_replay_record(base_record(source_namespace="ns-b", source_fixture_id="fixture-1"))

        self.assertEqual(first["record_id"], "ns-a:fixture-1")
        self.assertEqual(second["record_id"], "ns-b:fixture-1")
        self.assertNotEqual(first["record_fingerprint_sha256"], second["record_fingerprint_sha256"])

    def test_same_source_namespace_fixture_id_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(tmp)
            input_path = Path(tmp) / "input.json"
            input_path.write_text(json.dumps(base_record()), encoding="utf-8")

            import_historical_replay.import_records(self._args(input_path, paths, "ns-a"))

            with self.assertRaises(SystemExit) as ctx:
                import_historical_replay.import_records(self._args(input_path, paths, "ns-a"))
            self.assertIn("Refusing to overwrite", str(ctx.exception))

    def test_different_source_namespace_same_fixture_id_can_coexist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(tmp)
            input_path = Path(tmp) / "input.json"
            input_path.write_text(json.dumps(base_record()), encoding="utf-8")

            first = import_historical_replay.import_records(self._args(input_path, paths, "ns-a"))
            second = import_historical_replay.import_records(self._args(input_path, paths, "ns-b"))

            self.assertNotEqual(first["records"][0]["record_id"], second["records"][0]["record_id"])
            self.assertEqual(len(list(paths["output"].glob("*.json"))), 2)

    def test_current_world_cup_external_and_replay_conflict_is_quarantined(self) -> None:
        audit = contracts.validate_replay_record(
            base_record(current_world_cup=True, classification=["current_world_cup_external", "current_world_cup_replay"])
        )

        self.assertTrue(audit["quarantined"])
        self.assertIn("current_world_cup_external_replay_conflict", audit["quarantine_reasons"])

    def test_import_module_does_not_import_worldcup_predictor(self) -> None:
        source = (SCRIPTS / "import_historical_replay.py").read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        imported_names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_names.append(node.module)

        self.assertNotIn("worldcup_predictor", imported_names)
        self.assertNotIn("tune_model_params", imported_names)

    def test_import_module_does_not_write_snapshots(self) -> None:
        source = (SCRIPTS / "import_historical_replay.py").read_text(encoding="utf-8-sig")

        self.assertNotIn("prediction_snapshots", source)
        self.assertNotIn("write_snapshot", source)

    def test_import_does_not_modify_best_params(self) -> None:
        best_params = ROOT / "best_params.json"
        before = sha256_file(best_params)
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(tmp)
            input_path = Path(tmp) / "input.json"
            input_path.write_text(json.dumps(base_record()), encoding="utf-8")

            import_historical_replay.import_records(self._args(input_path, paths, "ns-a"))

        self.assertEqual(sha256_file(best_params), before)

    def test_sha256_manifest_records_input_and_output_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._paths(tmp)
            input_path = Path(tmp) / "input.jsonl"
            input_path.write_text(json.dumps(base_record()) + "\n", encoding="utf-8")

            manifest = import_historical_replay.import_records(self._args(input_path, paths, "ns-a"))

            self.assertEqual(manifest["input_sha256"], sha256_file(input_path))
            self.assertEqual(len(manifest["records"]), 1)
            self.assertEqual(manifest["records"][0]["record_id"], "ns-a:fixture-1")
            output_path = Path(manifest["records"][0]["path"])
            self.assertEqual(manifest["records"][0]["sha256"], sha256_file(output_path))
            manifest_path = Path(manifest["manifest_path"])
            self.assertTrue(manifest_path.exists())

    def _paths(self, tmp: str) -> dict[str, Path]:
        root = Path(tmp)
        return {
            "output": root / "normalized",
            "quarantine_output": root / "quarantined",
            "manifest_output": root / "manifests",
        }

    def _args(self, input_path: Path, paths: dict[str, Path], source_namespace: str) -> argparse.Namespace:
        return argparse.Namespace(
            input=input_path,
            source_namespace=source_namespace,
            output=paths["output"],
            quarantine_output=paths["quarantine_output"],
            manifest_output=paths["manifest_output"],
            pretty=True,
        )


if __name__ == "__main__":
    unittest.main()
