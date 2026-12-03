import unittest

from aic_drive.control.geometry import max_curvature_ahead
from aic_drive.control.pure_pursuit import PurePursuitConfig, PurePursuitController
from aic_drive.domain import EgoState, Observation, Pose2D, Vec2


class CurvatureTests(unittest.TestCase):
    def test_curve_produces_nonzero_curvature(self):
        path = (
            Vec2(0.0, 0.0),
            Vec2(0.0, -5.0),
            Vec2(1.0, -8.0),
            Vec2(4.0, -10.0),
        )
        curvature = max_curvature_ahead(path, Vec2(0.0, 0.0), 15.0)
        self.assertGreater(curvature, 0.0)

    def test_curve_limits_target_speed(self):
        path = (
            Vec2(0.0, 0.0),
            Vec2(0.0, -5.0),
            Vec2(1.0, -8.0),
            Vec2(4.0, -10.0),
        )
        controller = PurePursuitController(
            PurePursuitConfig(max_speed_mps=8.0)
        )
        observation = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(x=0.0, y=0.0, heading_rad=-1.5707963267948966),
                speed_mps=2.0,
            ),
            route=path,
        )
        command = controller.step(observation, target_speed_mps=8.0)
        self.assertLessEqual(command.throttle, 0.3)
        self.assertLess(command.throttle, 1.0)


if __name__ == "__main__":
    unittest.main()
