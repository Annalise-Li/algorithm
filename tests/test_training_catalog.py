import json
import unittest
from pathlib import Path


CATALOG_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "training_catalog.json"
)

EXPECTED_SCENES = (
    "车辆直行",
    "车辆停止",
    "车辆跟随",
    "车辆紧急停止",
    "直角转弯",
    "U型弯",
    "连续转弯",
    "环形转弯",
    "匝道行驶",
    "限速行驶",
    "车辆变道",
    "环岛驶入、驶出",
    "左侧车道超车",
    "辅路驶入、驶出",
    "复杂路况超车",
    "上下坡驻车",
    "丁字路口通行",
    "十字路口通行",
    "无保护左转",
    "有行人右转",
    "垂直车道泊车",
    "平行车道泊车",
    "异形车道泊车",
    "斜坡泊车",
    "绿灯禁行",
    "车辆汇入",
    "车辆切出",
)

ALLOWED_STATUSES = {
    "pending_ui",
    "retest_required",
    "partial_score_observed",
    "full_score_observed",
    "confirmed_full_score",
    "frozen_for_training",
}


class TrainingCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        cls.scenes = cls.catalog["scenes"]

    def test_catalog_contains_all_27_scenes_in_order(self):
        self.assertEqual(len(self.scenes), 27)
        self.assertEqual(
            tuple(scene["name"] for scene in self.scenes),
            EXPECTED_SCENES,
        )
        self.assertEqual(
            [scene["number"] for scene in self.scenes],
            list(range(1, 28)),
        )

    def test_scene_ids_are_unique_and_nonempty(self):
        scene_ids = [scene["scene_id"] for scene in self.scenes]
        self.assertTrue(all(scene_ids))
        self.assertEqual(len(scene_ids), len(set(scene_ids)))

    def test_score_targets_match_scene_groups(self):
        for scene in self.scenes:
            number = scene["number"]
            expected_base = 200 if 15 <= number <= 25 else 100
            self.assertEqual(scene["base_score"], expected_base)
            self.assertEqual(scene["max_score"], expected_base + 10)

    def test_required_catalog_fields_are_present(self):
        required_scene_fields = {
            "number",
            "scene_id",
            "name",
            "family",
            "base_score",
            "max_score",
            "split",
            "status",
            "latest_score",
            "confirmed_full_score_runs",
            "training_ready",
            "required_capabilities",
            "risk_tags",
            "run_ids",
            "static_scene_snapshots",
            "notes",
        }
        for scene in self.scenes:
            with self.subTest(scene=scene["scene_id"]):
                self.assertTrue(
                    required_scene_fields.issubset(scene)
                )
                self.assertIn(scene["split"], {"train", "validation", "test"})
                self.assertIn(scene["status"], ALLOWED_STATUSES)
                self.assertIsInstance(scene["training_ready"], bool)
                self.assertGreaterEqual(
                    scene["confirmed_full_score_runs"],
                    0,
                )

    def test_manifest_has_experiment_storage_and_run_schema(self):
        self.assertIsInstance(self.catalog["experiment_runs"], list)
        self.assertIn("required_fields", self.catalog["run_record_schema"])
        self.assertIn(
            "confirmation_policy",
            self.catalog,
        )
        self.assertEqual(
            self.catalog["confirmation_policy"][
                "required_consecutive_full_score_runs"
            ],
            2,
        )
        template = self.catalog["run_record_template"]
        self.assertTrue(
            set(
                self.catalog["run_record_schema"]["required_fields"]
            ).issubset(template)
        )

    def test_experiment_runs_reference_known_scenes(self):
        scene_ids = {scene["scene_id"] for scene in self.scenes}
        run_ids = {
            run["run_id"]
            for run in self.catalog["experiment_runs"]
        }
        for run in self.catalog["experiment_runs"]:
            with self.subTest(run=run.get("run_id", "")):
                self.assertIn(run["scene_id"], scene_ids)
        for scene in self.scenes:
            for run_id in scene["run_ids"]:
                with self.subTest(scene=scene["scene_id"], run=run_id):
                    self.assertIn(run_id, run_ids)


if __name__ == "__main__":
    unittest.main()
