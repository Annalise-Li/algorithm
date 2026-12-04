import tempfile
import unittest

from aic_drive.adapters.mock import MockBicycleAdapter
from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.control.safety import SafetySupervisor
from aic_drive.domain import (
    ControlCommand,
    EgoState,
    Observation,
    Pose2D,
    StepResult,
    Vec2,
)
from aic_drive.runtime.loop import run_episode
from aic_drive.runtime.recording import RunRecorder


class TimedAdapter:
    def __init__(self):
        self._timestamps = (0.0, 0.03, 0.06)
        self._index = 0
        self.controls = []

    def reset(self):
        return self._observation()

    def step(self, command):
        self.controls.append(command)
        self._index += 1
        return StepResult(
            observation=self._observation(),
            done=self._index >= len(self._timestamps) - 1,
        )

    def close(self):
        return None

    def _observation(self):
        return Observation(
            timestamp_s=self._timestamps[self._index],
            ego=EgoState(
                pose=Pose2D(x=0.0, y=0.0, heading_rad=0.0),
                speed_mps=0.0,
            ),
            route=(Vec2(0.0, 0.0), Vec2(10.0, 0.0)),
        )


class FullSteeringAlgorithm:
    def reset(self, observation):
        return None

    def step(self, observation):
        return ControlCommand(steering=1.0)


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

    def test_safety_steering_uses_observation_timestamps(self):
        adapter = TimedAdapter()
        run_episode(
            adapter=adapter,
            algorithm=FullSteeringAlgorithm(),
            safety=SafetySupervisor(),
            max_steps=2,
            dt_s=0.1,
        )

        self.assertAlmostEqual(adapter.controls[0].steering, 0.4)
        self.assertAlmostEqual(adapter.controls[1].steering, 0.52)


if __name__ == "__main__":
    unittest.main()

