import unittest

from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.control.scene_policy import SceneAwareController
from aic_drive.domain import EgoState, Observation, Pose2D, Vec2


def observation(scene_name, gap=None, x=0.0, speed=0.0, target=None):
    return Observation(
        timestamp_s=0.0,
        ego=EgoState(
            pose=Pose2D(x=x, y=0.0, heading_rad=0.0),
            speed_mps=speed,
        ),
        route=(Vec2(0.0, 0.0), Vec2(50.0, 0.0)),
        nearest_obstacle_distance_m=(
            None if gap is None else max(0.0, gap - 3.0)
        ),
        forward_obstacle_center_distance_m=gap,
        target_point=target,
        metadata={"scene_name": scene_name},
    )


class ScenePolicyTests(unittest.TestCase):
    def make_controller(self):
        controller = SceneAwareController(PurePursuitController())
        controller.reset(observation("车辆直行"))
        return controller

    def test_follow_scene_stops_inside_required_gap(self):
        controller = self.make_controller()
        command = controller.step(observation("车辆跟随", gap=4.5, speed=2.0))
        self.assertEqual(command.brake, 1.0)
        self.assertEqual(command.throttle, 0.0)

    def test_follow_scene_slows_before_target_gap(self):
        controller = self.make_controller()
        command = controller.step(observation("车辆跟随", gap=7.0, speed=0.5))
        self.assertGreater(command.throttle, 0.0)
        self.assertLess(command.throttle, 1.0)

    def test_emergency_scene_brakes_for_near_obstacle(self):
        controller = self.make_controller()
        command = controller.step(
            observation("车辆紧急停止", gap=5.0, speed=3.0)
        )
        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertLessEqual(command.brake, 0.08)

    def test_single_scene_stops_at_route_end(self):
        controller = self.make_controller()
        command = controller.step(
            observation("车辆停止", x=49.95, speed=0.05)
        )
        self.assertEqual(command.brake, 1.0)
        self.assertEqual(command.gear, "P")

    def test_stop_scene_uses_platform_target_point(self):
        controller = self.make_controller()
        command = controller.step(
            observation(
                "车辆停止",
                x=19.7,
                speed=0.05,
                target=Vec2(20.0, 0.0),
            )
        )
        self.assertEqual(command.gear, "D")
        self.assertLess(command.brake, 1.0)

    def test_emergency_scene_does_not_stop_at_route_end(self):
        controller = self.make_controller()
        command = controller.step(
            observation("车辆紧急停止", gap=20.0, x=49.95, speed=2.0)
        )
        self.assertEqual(command.gear, "D")
        self.assertGreater(command.throttle, 0.0)

    def test_emergency_scene_parks_after_stopping_at_gap(self):
        controller = self.make_controller()
        command = controller.step(
            observation("车辆紧急停止", gap=5.1, speed=0.05)
        )
        self.assertEqual(command.gear, "P")
        self.assertEqual(command.brake, 1.0)

    def test_basic_scene_speed_limits(self):
        controller = self.make_controller()
        self.assertEqual(controller._scene_speed("直角转弯"), 3.5)
        self.assertEqual(controller._scene_speed("U型弯"), 3.0)
        self.assertEqual(controller._scene_speed("连续转弯"), 3.0)
        self.assertEqual(controller._scene_speed("环形转弯"), 8.0)
        self.assertEqual(controller._scene_speed("匝道行驶"), 8.0)

    def test_timed_sweeping_scenes_use_scene_throttle_profile(self):
        controller = self.make_controller()

        ring = controller.step(observation("环形转弯"))
        ramp = controller.step(observation("匝道行驶"))

        self.assertAlmostEqual(ring.throttle, 0.35)
        self.assertAlmostEqual(ramp.throttle, 0.30)

    def test_timed_sweeping_scenes_do_not_brake_for_route_end(self):
        controller = self.make_controller()

        for scene_name in ("环形转弯", "匝道行驶"):
            with self.subTest(scene_name=scene_name):
                command = controller.step(
                    observation(scene_name, x=49.95, speed=2.0)
                )
                self.assertEqual(command.gear, "D")
                self.assertGreater(command.throttle, 0.0)


if __name__ == "__main__":
    unittest.main()
