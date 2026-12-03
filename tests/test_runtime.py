import tempfile
import unittest

from aic_drive.adapters.mock import MockBicycleAdapter
from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.control.safety import SafetySupervisor
from aic_drive.runtime.loop import run_episode
from aic_drive.runtime.recording import RunRecorder


class RuntimeTests(unittest.TestCase):
    def test_mock_episode_reaches_target(self):
        adapter = MockBicycleAdapter()
        summary = run_episode(
            adapter=adapter,
            algorithm=PurePursuitController(),
            safety=SafetySupervisor(),
            max_steps=500,
            dt_s=adapter.dt_s,
        )
        self.assertTrue(summary.done)
        self.assertEqual(summary.info["reason"], "target_reached")
        self.assertGreater(summary.steps, 0)

    def test_episode_can_be_recorded(self):
        adapter = MockBicycleAdapter()
        with tempfile.TemporaryDirectory() as directory:
            recorder = RunRecorder(directory)
            summary = run_episode(
                adapter=adapter,
                algorithm=PurePursuitController(),
                safety=SafetySupervisor(),
                recorder=recorder,
                max_steps=500,
                dt_s=adapter.dt_s,
            )
            recorder.close()
            self.assertTrue(summary.done)
            self.assertTrue((recorder.run_dir / "metadata.json").exists())
            self.assertTrue((recorder.run_dir / "steps.jsonl").exists())
            self.assertTrue((recorder.run_dir / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()

