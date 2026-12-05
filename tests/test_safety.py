import unittest

from aic_drive.control.safety import SafetyConfig, SafetySupervisor
from aic_drive.domain import ControlCommand, EgoState, Observation, Pose2D


def observation(
    speed=0.0,
    obstacle=None,
    acceleration=0.0,
    scene_name="",
    timestamp=0.0,
):
    return Observation(
        timestamp_s=timestamp,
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
        supervisor = SafetySupervisor(
            SafetyConfig(
                obstacle_stop_distance_m=3.0,
                throttle_rise_rate_per_s=10.0,
            )
        )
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
        supervisor = SafetySupervisor(
            SafetyConfig(
                obstacle_stop_distance_m=3.0,
                throttle_rise_rate_per_s=10.0,
            )
        )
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

    def test_excessive_acceleration_holds_throttle(self):
        supervisor = SafetySupervisor(SafetyConfig(max_acceleration_mps2=5.0))
        decision = supervisor.apply(
            ControlCommand(throttle=1.0),
            observation(speed=3.0, acceleration=6.0),
            dt_s=0.1,
        )
        self.assertEqual(decision.command.throttle, 0.0)
        self.assertEqual(decision.command.brake, 0.0)
        self.assertIn("acceleration_limit", decision.reasons)
        self.assertIn("acceleration_hold", decision.reasons)

    def test_soft_acceleration_limit_holds_without_hard_limit_event(self):
        supervisor = SafetySupervisor(
            SafetyConfig(
                acceleration_soft_limit_mps2=3.0,
                max_acceleration_mps2=5.0,
            )
        )

        decision = supervisor.apply(
            ControlCommand(throttle=0.1),
            observation(acceleration=3.5, timestamp=1.0),
            dt_s=0.1,
        )

        self.assertEqual(decision.command.throttle, 0.0)
        self.assertIn("acceleration_hold", decision.reasons)
        self.assertNotIn("acceleration_limit", decision.reasons)

    def test_rising_acceleration_trend_holds_before_soft_limit(self):
        supervisor = SafetySupervisor(
            SafetyConfig(
                acceleration_soft_limit_mps2=3.0,
                acceleration_preempt_limit_mps2=2.5,
            )
        )
        supervisor.apply(
            ControlCommand(throttle=0.01),
            observation(acceleration=0.4, timestamp=1.0),
            dt_s=0.03,
        )

        decision = supervisor.apply(
            ControlCommand(throttle=0.01),
            observation(acceleration=1.6, timestamp=1.03),
            dt_s=0.03,
        )

        self.assertEqual(decision.command.throttle, 0.0)
        self.assertIn("acceleration_preemptive_hold", decision.reasons)
        self.assertNotIn("acceleration_limit", decision.reasons)

    def test_acceleration_hold_blocks_immediate_throttle_resume(self):
        supervisor = SafetySupervisor(
            SafetyConfig(
                acceleration_soft_limit_mps2=3.0,
                acceleration_hold_s=0.5,
            )
        )
        supervisor.apply(
            ControlCommand(throttle=0.1),
            observation(acceleration=4.0, timestamp=1.0),
            dt_s=0.1,
        )

        held = supervisor.apply(
            ControlCommand(throttle=0.1),
            observation(timestamp=1.3),
            dt_s=0.1,
        )

        self.assertEqual(held.command.throttle, 0.0)
        self.assertIn("acceleration_hold", held.reasons)

    def test_acceleration_hold_expires_before_throttle_ramps_again(self):
        supervisor = SafetySupervisor(
            SafetyConfig(
                acceleration_soft_limit_mps2=3.0,
                acceleration_hold_s=0.5,
                throttle_rise_rate_per_s=0.2,
            )
        )
        supervisor.apply(
            ControlCommand(throttle=0.1),
            observation(acceleration=4.0, timestamp=1.0),
            dt_s=0.1,
        )

        recovered = supervisor.apply(
            ControlCommand(throttle=0.1),
            observation(timestamp=1.5),
            dt_s=0.1,
        )

        self.assertAlmostEqual(recovered.command.throttle, 0.02)
        self.assertNotIn("acceleration_hold", recovered.reasons)
        self.assertIn("throttle_rate_limited", recovered.reasons)

    def test_negative_acceleration_does_not_trigger_hold(self):
        supervisor = SafetySupervisor()

        decision = supervisor.apply(
            ControlCommand(throttle=0.1),
            observation(acceleration=-4.0, timestamp=1.0),
            dt_s=0.1,
        )

        self.assertNotIn("acceleration_hold", decision.reasons)

    def test_throttle_rise_is_rate_limited(self):
        supervisor = SafetySupervisor(
            SafetyConfig(throttle_rise_rate_per_s=0.2)
        )

        decision = supervisor.apply(
            ControlCommand(throttle=0.2),
            observation(timestamp=1.0),
            dt_s=0.1,
        )

        self.assertAlmostEqual(decision.command.throttle, 0.02)
        self.assertIn("throttle_rate_limited", decision.reasons)


if __name__ == "__main__":
    unittest.main()

