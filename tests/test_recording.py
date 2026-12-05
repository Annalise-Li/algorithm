import json
import tempfile
import unittest
from pathlib import Path

from aic_drive.domain import (
    ControlCommand,
    EgoState,
    Observation,
    ObstacleObservation,
    Pose2D,
    StepResult,
    TrafficLightObservation,
    Vec2,
)
from aic_drive.runtime.recording import RunRecorder, iter_replay


class RecordingTests(unittest.TestCase):
    def test_observation_round_trip_preserves_traffic_lights(self):
        observation = Observation(
            timestamp_s=1.0,
            ego=EgoState(
                pose=Pose2D(x=0.0, y=0.0, heading_rad=0.0),
                speed_mps=2.0,
                length_m=4.0,
                width_m=1.8,
            ),
            traffic_lights=(
                TrafficLightObservation(
                    road_id="road-1",
                    position=Vec2(20.0, 0.0),
                    straight_state="RED",
                    left_state="GREEN",
                    right_state="YELLOW",
                    straight_remaining_s=8.0,
                    stop_line=Vec2(18.0, 0.0),
                ),
            ),
            stop_sign_lines=(Vec2(15.0, 0.0),),
            obstacles=(
                ObstacleObservation(
                    id=3,
                    kind="PEDESTRIAN",
                    position=Vec2(12.0, 1.0),
                    heading_rad=0.5,
                    length_m=1.0,
                    width_m=0.8,
                    velocity_mps=Vec2(0.4, 0.0),
                    extra_info="crossing",
                ),
            ),
        )

        restored = Observation.from_dict(observation.to_dict())

        self.assertEqual(restored, observation)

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

