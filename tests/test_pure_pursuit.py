import unittest

from aic_drive.control.pure_pursuit import PurePursuitConfig, PurePursuitController
from aic_drive.domain import EgoState, Observation, Pose2D, Vec2


def observation(route, heading=0.0, speed=0.0):
    return Observation(
        timestamp_s=0.0,
        ego=EgoState(
            pose=Pose2D(x=0.0, y=0.0, heading_rad=heading),
            speed_mps=speed,
        ),
        route=route,
    )


class PurePursuitTests(unittest.TestCase):
    def test_straight_path_has_zero_steering(self):
        controller = PurePursuitController(PurePursuitConfig())
        obs = observation((Vec2(0.0, 0.0), Vec2(20.0, 0.0)))
        command = controller.step(obs)
        self.assertAlmostEqual(command.steering, 0.0, places=5)
        self.assertGreater(command.throttle, 0.0)

    def test_left_target_has_positive_steering(self):
        controller = PurePursuitController(PurePursuitConfig())
        obs = observation((Vec2(0.0, 0.0), Vec2(10.0, 5.0)))
        command = controller.step(obs)
        self.assertGreater(command.steering, 0.0)

    def test_empty_route_brakes(self):
        controller = PurePursuitController()
        command = controller.step(observation(()))
        self.assertEqual(command.brake, 1.0)
        self.assertEqual(command.throttle, 0.0)

    def test_cross_track_feedback_steers_toward_path(self):
        route = (Vec2(0.0, 0.0), Vec2(20.0, 0.0))
        obs = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(x=0.0, y=-1.0, heading_rad=0.0),
                speed_mps=2.0,
            ),
            route=route,
        )
        with_feedback = PurePursuitController().step(obs)
        without_feedback = PurePursuitController(
            PurePursuitConfig(cross_track_gain_per_m=0.0)
        ).step(obs)
        self.assertGreater(with_feedback.steering, without_feedback.steering)

    def test_explicit_stop_point_stops_before_route_end(self):
        route = (Vec2(0.0, 0.0), Vec2(50.0, 0.0))
        obs = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(x=20.1, y=0.0, heading_rad=0.0),
                speed_mps=0.05,
            ),
            route=route,
        )
        command = PurePursuitController().step(
            obs,
            stop_at_route_end=True,
            stop_point=Vec2(20.0, 0.0),
        )
        self.assertEqual(command.gear, "P")
        self.assertEqual(command.brake, 1.0)

    def test_throttle_is_cut_when_acceleration_guard_is_exceeded(self):
        controller = PurePursuitController()
        obs = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(x=0.0, y=0.0, heading_rad=0.0),
                speed_mps=1.0,
                acceleration_mps2=4.0,
            ),
            route=(Vec2(0.0, 0.0), Vec2(20.0, 0.0)),
        )
        command = controller.step(obs, target_speed_mps=8.0)
        self.assertEqual(command.throttle, 0.0)

    def test_throttle_gain_and_limit_can_be_overridden_per_scene(self):
        controller = PurePursuitController()
        obs = observation(
            (Vec2(0.0, 0.0), Vec2(20.0, 0.0)),
            speed=4.0,
        )

        default = controller.step(obs, target_speed_mps=8.0)
        overridden = controller.step(
            obs,
            target_speed_mps=8.0,
            throttle_speed_gain_per_mps=0.08,
            max_throttle=0.25,
        )

        self.assertAlmostEqual(default.throttle, 0.08)
        self.assertAlmostEqual(overridden.throttle, 0.25)

    def test_passed_stop_point_does_not_request_throttle(self):
        route = (Vec2(0.0, 0.0), Vec2(50.0, 0.0))
        obs = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(x=20.4, y=0.0, heading_rad=0.0),
                speed_mps=0.5,
            ),
            route=route,
        )
        command = PurePursuitController().step(
            obs,
            stop_at_route_end=True,
            stop_point=Vec2(20.0, 0.0),
        )
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)

    def test_parking_stop_tolerance_can_be_overridden(self):
        controller = PurePursuitController()
        obs = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(x=19.8, y=0.0, heading_rad=0.0),
                speed_mps=0.18,
            ),
            route=(Vec2(0.0, 0.0), Vec2(50.0, 0.0)),
        )

        command = controller.step(
            obs,
            stop_at_route_end=True,
            stop_point=Vec2(20.0, 0.0),
            stop_distance_tolerance_m=0.25,
            stop_speed_mps=0.20,
        )

        self.assertEqual(command.gear, "P")
        self.assertEqual(command.brake, 1.0)


if __name__ == "__main__":
    unittest.main()

