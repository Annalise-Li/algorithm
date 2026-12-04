import json
import tempfile
import unittest
from pathlib import Path

from aic_drive.domain import ControlCommand, EgoState, Observation, Pose2D, StepResult, Vec2
from aic_drive.runtime.recording import RunRecorder, iter_replay


class RecordingTests(unittest.TestCase):
    def test_control_command_round_trip_preserves_lights(self):
        command = ControlCommand(
            throttle=0.2,
            left_blinker_on=True,
            hazard_lights_on=True,
            headlights_on=True,
        )

        restored = ControlCommand.from_dict(command.to_dict())

        self.assertEqual(restored, command)

    def test_round_trip_replay(self):
        observation = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(x=1.0, y=2.0, heading_rad=0.5),
                speed_mps=3.0,
            ),
            route=(Vec2(0.0, 0.0), Vec2(10.0, 0.0)),
        )
        next_observation = Observation(
            timestamp_s=0.1,
            ego=EgoState(
                pose=Pose2D(x=1.3, y=2.0, heading_rad=0.5),
                speed_mps=3.1,
            ),
            route=observation.route,
        )
        raw_command = ControlCommand(throttle=0.6, steering=0.1)
        command = ControlCommand(throttle=0.5, steering=0.1)
        result = StepResult(
            observation=next_observation,
            done=False,
            reward=0.0,
            info={"test": True},
        )

        with tempfile.TemporaryDirectory() as directory:
            recorder = RunRecorder(directory)
            recorder.start({"adapter": "test"})
            recorder.record_step(
                step=0,
                observation=observation,
                raw_command=raw_command,
                command=command,
                safety_reasons=("test_reason",),
                result=result,
            )
            recorder.finish({"done": False})
            recorder.close()

            frames = list(iter_replay(recorder.run_dir))
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].observation, observation)
            self.assertEqual(frames[0].command, command)
            self.assertEqual(frames[0].safety_reasons, ("test_reason",))
            metadata = json.loads(recorder.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["adapter"], "test")


if __name__ == "__main__":
    unittest.main()

