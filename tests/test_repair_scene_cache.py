import json
import tempfile
import unittest
from pathlib import Path

from scripts.repair_scene_cache import repair_json_file


class RepairSceneCacheTests(unittest.TestCase):
    def test_repairs_concatenated_json_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route"
            first = [{"x": 0.0, "y": 0.0, "z": 0.0}]
            second = [{"x": 1.0, "y": 1.0, "z": 0.0}]
            path.write_text(
                json.dumps(first) + json.dumps(second),
                encoding="utf-8",
            )

            result = repair_json_file(path)

            self.assertTrue(result.startswith("repaired"))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), first)

    def test_valid_json_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "route"
            path.write_text('[{"x": 0.0, "y": 0.0, "z": 0.0}]', encoding="utf-8")

            self.assertEqual(repair_json_file(path), "ok")


if __name__ == "__main__":
    unittest.main()
