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


if __name__ == "__main__":
    unittest.main()

