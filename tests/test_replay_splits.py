from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import audit_historical_replay_dataset
import historical_replay_contracts as contracts
import replay_splits


def deterministic_feature(data_as_of: str) -> dict:
    return {
        "value": {"home": 1700, "away": 1650},
        "source": "unit-test",
        "source_url": None,
        "source_captured_at": None,
        "data_as_of": data_as_of,
        "derivation": "deterministic_replay",
        "derived_from_fixture_ids": [],
    }


def record(index: int, *, namespace: str = "ns", fixture_id: str | None = None, kickoff: str | None = None) -> dict:
    kickoff_dt = datetime(2020, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=index)
    if kickoff:
        kickoff_dt = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
    data_dt = kickoff_dt - timedelta(hours=12)
    raw = {
        "source_namespace": namespace,
        "source_fixture_id": fixture_id or f"fixture-{index:03d}",
        "fixture_id": fixture_id or f"fixture-{index:03d}",
        "kickoff_at": kickoff_dt.isoformat(),
        "home_team": f"Home {index}",
        "away_team": f"Away {index}",
        "competition_type": "world_cup_qualifier" if index % 2 else "friendly",
        "pre_match_features": {"elo": deterministic_feature(data_dt.isoformat())},
        "postmatch_labels": {},
    }
    return contracts.normalize_replay_record(raw)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ReplaySplitTests(unittest.TestCase):
    def test_records_are_sorted_by_kickoff_at(self) -> None:
        rows = [record(5), record(1), record(3), record(2), record(4)]

        manifest = replay_splits.build_replay_splits(rows, {})
        ordered = [item["kickoff_at"] for name in replay_splits.SPLIT_NAMES for item in manifest["splits"][name]]

        self.assertEqual(ordered, sorted(ordered))

    def test_train_validation_holdout_do_not_overlap(self) -> None:
        manifest = replay_splits.build_replay_splits([record(i) for i in range(10)], {})
        buckets = [
            {item["record_id"] for item in manifest["splits"][name]}
            for name in replay_splits.SPLIT_NAMES
        ]

        self.assertFalse(buckets[0] & buckets[1])
        self.assertFalse(buckets[0] & buckets[2])
        self.assertFalse(buckets[1] & buckets[2])

    def test_same_kickoff_records_are_not_split(self) -> None:
        same_time = "2020-01-04T12:00:00+00:00"
        rows = [record(0), record(1), record(2), record(30, kickoff=same_time), record(31, kickoff=same_time), record(5)]

        manifest = replay_splits.build_replay_splits(rows, {})
        location = {}
        for split_name in replay_splits.SPLIT_NAMES:
            for item in manifest["splits"][split_name]:
                location[item["record_id"]] = split_name

        self.assertEqual(location["ns:fixture-030"], location["ns:fixture-031"])
        self.assertEqual(replay_splits.validate_split_integrity(manifest, rows), [])

    def test_validation_and_holdout_have_no_future_leakage(self) -> None:
        rows = [record(i) for i in range(12)]
        manifest = replay_splits.build_replay_splits(rows, {})

        self.assertEqual(replay_splits.validate_split_integrity(manifest, rows), [])

    def test_walk_forward_train_max_is_before_evaluation(self) -> None:
        folds = replay_splits.assign_walk_forward_folds([record(i) for i in range(5)], {})
        eligible = [fold for fold in folds if fold["eligible"]]

        self.assertTrue(eligible)
        for fold in eligible:
            self.assertLess(fold["train_max_kickoff_at"], fold["evaluation_kickoff_at"])

    def test_evaluation_record_never_enters_own_train(self) -> None:
        folds = replay_splits.assign_walk_forward_folds([record(i) for i in range(5)], {})

        for fold in folds:
            self.assertNotIn(fold["evaluation_record_id"], fold["train_record_ids"])

    def test_tier_b_tier_c_and_quarantined_records_are_excluded(self) -> None:
        tier_b = contracts.normalize_replay_record({**record(100), "pre_match_features": {}, "postmatch_labels": {}})
        tier_c = contracts.normalize_replay_record({**record(101), "pre_match_features": {}, "postmatch_labels": {"home_goals": 1}})
        quarantined = contracts.normalize_replay_record({**record(102), "kickoff_at": "2020-01-01T12:00:00"})
        rows = [record(i) for i in range(3)] + [tier_b, tier_c, quarantined]

        manifest = replay_splits.build_replay_splits(rows, {})
        excluded = {item["record_id"] for item in manifest["excluded_records"]}

        self.assertIn(tier_b["record_id"], excluded)
        self.assertIn(tier_c["record_id"], excluded)
        self.assertIn(quarantined["record_id"], excluded)

    def test_current_world_cup_external_does_not_enter_split(self) -> None:
        external = contracts.normalize_replay_record(
            {
                **record(200),
                "current_world_cup": True,
                "has_frozen_snapshot": True,
                "competition": "FIFA World Cup",
                "season": 2026,
                "frozen_snapshot": {"schema_version": 2, "stage_validation": {"status": "valid"}},
            }
        )
        manifest = replay_splits.build_replay_splits([record(i) for i in range(3)] + [external], {})

        self.assertIn(external["record_id"], {item["record_id"] for item in manifest["excluded_records"]})

    def test_current_world_cup_replay_does_not_enter_split(self) -> None:
        replay = contracts.normalize_replay_record(
            {**record(201), "current_world_cup": True, "competition": "FIFA World Cup", "season": 2026}
        )
        manifest = replay_splits.build_replay_splits([record(i) for i in range(3)] + [replay], {})

        self.assertIn(replay["record_id"], {item["record_id"] for item in manifest["excluded_records"]})

    def test_insufficient_sample_does_not_force_split(self) -> None:
        manifest = replay_splits.build_replay_splits([record(1), record(2)], {})

        self.assertEqual(manifest["status"], "insufficient_sample")
        self.assertEqual(manifest["split_counts"], {"historical_train": 0, "historical_validation": 0, "historical_holdout": 0})

    def test_dataset_gate_excludes_current_world_cup_external(self) -> None:
        rows = [record(i) for i in range(99)]
        external = contracts.normalize_replay_record(
            {
                **record(300),
                "current_world_cup": True,
                "has_frozen_snapshot": True,
                "competition": "FIFA World Cup",
                "season": 2026,
            }
        )
        split = replay_splits.build_replay_splits(rows + [external], {})
        report = replay_splits.build_audit_report(rows + [external], split, [])

        self.assertEqual(report["dataset_gate"]["tier_a_unique_fixtures"], 99)
        self.assertFalse(report["dataset_gate"]["historical_research_eligible"])

    def test_audit_outputs_only_reports_and_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            normalized = root / "normalized"
            quarantined = root / "quarantined"
            reports = root / "reports"
            manifests = root / "manifests"
            normalized.mkdir()
            quarantined.mkdir()
            for item in [record(i) for i in range(3)]:
                (normalized / f"{item['record_fingerprint_sha256']}.json").write_text(json.dumps(item), encoding="utf-8")

            result = audit_historical_replay_dataset.audit_dataset(
                argparse.Namespace(
                    normalized_dir=normalized,
                    quarantined_dir=quarantined,
                    reports_output=reports,
                    manifest_output=manifests,
                    run_id="unit",
                    overwrite=False,
                    pretty=True,
                )
            )

            self.assertTrue(Path(result["split_manifest_path"]).is_relative_to(manifests.resolve()))
            self.assertTrue(Path(result["walk_forward_path"]).is_relative_to(manifests.resolve()))
            self.assertTrue(Path(result["audit_report_path"]).is_relative_to(reports.resolve()))
            self.assertFalse((root / "prediction_snapshots").exists())

    def test_modules_do_not_import_worldcup_predictor(self) -> None:
        for filename in ("replay_splits.py", "audit_historical_replay_dataset.py"):
            tree = ast.parse((SCRIPTS / filename).read_text(encoding="utf-8-sig"))
            imported = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.append(node.module)
            self.assertNotIn("worldcup_predictor", imported)
            self.assertNotIn("tune_model_params", imported)

    def test_audit_does_not_modify_best_params(self) -> None:
        best_params = ROOT / "best_params.json"
        before = sha256_file(best_params)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("normalized", "quarantined", "reports", "manifests"):
                (root / name).mkdir()
            audit_historical_replay_dataset.audit_dataset(
                argparse.Namespace(
                    normalized_dir=root / "normalized",
                    quarantined_dir=root / "quarantined",
                    reports_output=root / "reports",
                    manifest_output=root / "manifests",
                    run_id="unit-empty",
                    overwrite=False,
                    pretty=False,
                )
            )

        self.assertEqual(sha256_file(best_params), before)

    def test_same_fixture_different_namespace_keeps_record_ids_but_dedupes_fixture_gate(self) -> None:
        rows = [
            record(1, namespace="a", fixture_id="shared-fixture"),
            record(2, namespace="b", fixture_id="shared-fixture", kickoff="2020-01-02T13:00:00+00:00"),
            record(3),
        ]
        split = replay_splits.build_replay_splits(rows, {})
        report = replay_splits.build_audit_report(rows, split, [])

        self.assertEqual({row["record_id"] for row in rows[:2]}, {"a:shared-fixture", "b:shared-fixture"})
        self.assertEqual(report["dataset_gate"]["tier_a_unique_fixtures"], 2)

    def test_same_run_id_refuses_overwrite_unless_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = self._audit_args(Path(tmp), run_id="same")
            audit_historical_replay_dataset.audit_dataset(args)

            with self.assertRaises(SystemExit):
                audit_historical_replay_dataset.audit_dataset(args)

            args.overwrite = True
            result = audit_historical_replay_dataset.audit_dataset(args)
            self.assertEqual(result["run_id"], "same")

    def test_different_run_ids_generate_different_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = audit_historical_replay_dataset.audit_dataset(self._audit_args(root, run_id="one"))
            second = audit_historical_replay_dataset.audit_dataset(self._audit_args(root, run_id="two"))

            self.assertNotEqual(first["split_manifest_path"], second["split_manifest_path"])
            self.assertTrue(Path(first["split_manifest_path"]).exists())
            self.assertTrue(Path(second["split_manifest_path"]).exists())

    def test_manifest_records_input_file_hashes_and_empty_dataset_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._audit_args(root, run_id="hashes")
            item = record(1)
            path = args.normalized_dir / "one.json"
            path.write_text(json.dumps(item), encoding="utf-8")

            result = audit_historical_replay_dataset.audit_dataset(args)
            manifest = json.loads(Path(result["split_manifest_path"]).read_text(encoding="utf-8"))

            self.assertEqual(manifest["input_file_hashes"][str(path.resolve())], sha256_file(path))
            self.assertEqual(manifest["run_id"], "hashes")
            self.assertIn("candidate_pool_fingerprint_sha256", manifest)

        with tempfile.TemporaryDirectory() as tmp:
            result = audit_historical_replay_dataset.audit_dataset(self._audit_args(Path(tmp), run_id="empty"))
            manifest = json.loads(Path(result["split_manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["candidate_pool_count"], 0)
            self.assertEqual(manifest["input_file_hashes"], {})

    def _audit_args(self, root: Path, *, run_id: str) -> argparse.Namespace:
        for name in ("normalized", "quarantined", "reports", "manifests"):
            (root / name).mkdir(exist_ok=True)
        return argparse.Namespace(
            normalized_dir=root / "normalized",
            quarantined_dir=root / "quarantined",
            reports_output=root / "reports",
            manifest_output=root / "manifests",
            run_id=run_id,
            overwrite=False,
            pretty=True,
        )


if __name__ == "__main__":
    unittest.main()
