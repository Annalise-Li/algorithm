import unittest

from aic_drive.control.safety import SafetyConfig, SafetySupervisor
from aic_drive.domain import ControlCommand, EgoState, Observation, Pose2D


def observation(speed=0.0, obstacle=None, acceleration=0.0, scene_name=""):
    return Observation(
        timestamp_s=0.0,
        ego=EgoState(
            pose=Pose2D(x=0.0, y=0.0, heading_rad=0.0),
            speed_mps=speed,
            acceleration_mps2=acceleration,
        ),
        nearest_obstacle_distance_m=obstacle,
        metadata={"scene_name": scene_name},
    )


class SafetyTests(unittest.TestCase):
    def test_steering_rate_is_limited(self):
        supervisor = SafetySupervisor(SafetyConfig(max_steering_rate_per_s=2.0))
        decision = supervisor.apply(
            ControlCommand(throttle=0.5, steering=1.0),
            observation(),
            dt_s=0.1,
        )
        self.assertAlmostEqual(decision.command.steering, 0.2)
        self.assertIn("steering_rate_limited", decision.reasons)

    def test_near_obstacle_forces_emergency_stop(self):
        supervisor = SafetySupervisor(SafetyConfig(obstacle_stop_distance_m=3.0))
        decision = supervisor.apply(
            ControlCommand(throttle=1.0),
            observation(speed=2.0, obstacle=2.0),
            dt_s=0.1,
        )
        self.assertTrue(decision.command.emergency_stop)
        self.assertEqual(decision.command.brake, 1.0)
        self.assertIn("obstacle_stop_distance", decision.reasons)

    def test_scene_gap_control_bypasses_generic_obstacle_braking(self):
        supervisor = SafetySupervisor(SafetyConfig(obstacle_stop_distance_m=3.0))
        decision = supervisor.apply(
            ControlCommand(brake=0.05),
            observation(
                speed=1.0,
                obstacle=2.0,
                scene_name="车辆紧急停止",
            ),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.brake, 0.05)
        self.assertFalse(decision.command.emergency_stop)
        self.assertNotIn("obstacle_stop_distance", decision.reasons)

    def test_lane_change_scene_bypasses_adjacent_obstacle_braking(self):
        supervisor = SafetySupervisor(SafetyConfig(obstacle_stop_distance_m=3.0))
        decision = supervisor.apply(
            ControlCommand(throttle=0.2),
            observation(
                speed=3.0,
                obstacle=2.0,
                scene_name="车辆变道",
            ),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.throttle, 0.2)
        self.assertEqual(decision.command.brake, 0.0)
        self.assertNotIn("obstacle_stop_distance", decision.reasons)

    def test_overtake_scene_bypasses_generic_obstacle_braking(self):
        supervisor = SafetySupervisor(SafetyConfig(obstacle_stop_distance_m=3.0))
        decision = supervisor.apply(
            ControlCommand(throttle=0.2),
            observation(
                speed=3.0,
                obstacle=2.0,
                scene_name="左侧车道超车",
            ),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.throttle, 0.2)
        self.assertEqual(decision.command.brake, 0.0)
        self.assertNotIn("obstacle_stop_distance", decision.reasons)

    def test_parking_scene_uses_planned_path_clearance(self):
        supervisor = SafetySupervisor(
            SafetyConfig(obstacle_stop_distance_m=3.0)
        )
        decision = supervisor.apply(
            ControlCommand(throttle=0.02),
            observation(
                speed=0.5,
                obstacle=2.0,
                scene_name="平行车道泊车",
            ),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.throttle, 0.02)
        self.assertFalse(decision.command.emergency_stop)
        self.assertNotIn("obstacle_stop_distance", decision.reasons)

    def test_safety_preserves_vehicle_lights(self):
        supervisor = SafetySupervisor()

        decision = supervisor.apply(
            ControlCommand(
                throttle=0.2,
                left_blinker_on=True,
                right_blinker_on=False,
                hazard_lights_on=True,
                headlights_on=True,
            ),
            observation(speed=1.0),
            dt_s=0.1,
        )

        self.assertTrue(decision.command.left_blinker_on)
        self.assertFalse(decision.command.right_blinker_on)
        self.assertTrue(decision.command.hazard_lights_on)
        self.assertTrue(decision.command.headlights_on)

    def test_overspeed_forces_braking(self):
        supervisor = SafetySupervisor(SafetyConfig(max_speed_mps=5.0))
        decision = supervisor.apply(
            ControlCommand(throttle=1.0),
            observation(speed=6.0),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.brake, 1.0)
        self.assertIn("overspeed", decision.reasons)

    def test_obstacle_slowdown_uses_bounded_brake(self):
        supervisor = SafetySupervisor(
            SafetyConfig(
                obstacle_stop_distance_m=3.0,
                obstacle_slow_distance_m=8.0,
                obstacle_slow_brake=0.08,
            )
        )
        decision = supervisor.apply(
            ControlCommand(),
            observation(speed=6.0, obstacle=4.0),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.brake, 0.08)
        self.assertIn("obstacle_slowdown", decision.reasons)

    def test_excessive_acceleration_is_reported_without_braking(self):
        supervisor = SafetySupervisor(SafetyConfig(max_acceleration_mps2=5.0))
        decision = supervisor.apply(
            ControlCommand(throttle=1.0),
            observation(speed=3.0, acceleration=6.0),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.throttle, 1.0)
        self.assertEqual(decision.command.brake, 0.0)
        self.assertIn("acceleration_limit", decision.reasons)


if __name__ == "__main__":
    unittest.main()

