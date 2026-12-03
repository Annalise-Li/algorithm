import unittest
from pathlib import Path

from aic_drive.config import load_config


class ConfigTests(unittest.TestCase):
    def test_default_config_loads(self):
        config_path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        config = load_config(config_path)
        self.assertGreater(config.control.lookahead_max_m, config.control.lookahead_min_m)
        self.assertGreater(config.runtime.max_steps, 0)
        self.assertGreater(config.safety.obstacle_slow_distance_m, config.safety.obstacle_stop_distance_m)


if __name__ == "__main__":
    unittest.main()
