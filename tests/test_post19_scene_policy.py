import unittest

from aic_drive.control.post19_scene_policy import (
    SUPPORTED_POST19_SCENES,
    Post19SceneController,
)
from aic_drive.control.pure_pursuit import (
    PurePursuitConfig,
    PurePursuitController,
)
from aic_drive.control.scene_policy import SceneAwareController
from aic_drive.domain import (
    ControlCommand,
    EgoState,
    Observation,
    ObstacleObservation,
    Pose2D,
    TrafficLightObservation,
    Vec2,
)


class FixedCommandFollower:
    config = PurePursuitConfig(max_speed_mps=8.33)
    _route_progress_index = 0

    def __init__(self, command):
        self.command = command

    def reset(self, observation):
        return None

    def step(self, observation, **kwargs):
        self.last_observation = observation
        self.last_kwargs = kwargs
        return self.command


def observation(
    scene_name,
    *,
    x=0.0,
    y=0.0,
    speed=0.0,
    route=None,
    target=None,
    traffic_lights=(),
    obstacles=(),
):
    return Observation(
        timestamp_s=0.0,
        ego=EgoState(
            pose=Pose2D(x=x, y=y, heading_rad=0.0),
            speed_mps=speed,
        ),
        route=(
            (Vec2(0.0, 0.0), Vec2(50.0, 0.0))
            if route is None
            else route
        ),
        traffic_lights=traffic_lights,
        obstacles=obstacles,
        target_point=target,
        metadata={"scene_name": scene_name},
    )


def traffic_light(
    *,
    straight="GREEN",
    left="GREEN",
    right="GREEN",
    x=20.0,
    stop_x=20.0,
):
    return TrafficLightObservation(
        road_id="road-1",
        position=Vec2(x, 0.0),
        straight_state=straight,
        left_state=left,
        right_state=right,
        stop_line=Vec2(stop_x, 0.0),
    )


class Post19ScenePolicyTests(unittest.TestCase):
    def make_controller(self, initial):
        controller = SceneAwareController(PurePursuitController())
        controller.reset(initial)
        return controller

    def test_supported_scene_names_cover_only_special_post19_scenes(self):
        self.assertEqual(
            set(SUPPORTED_POST19_SCENES),
            {
                "有行人右转",
                "绿灯禁行",
                "车辆汇入",
                "车辆切出",
            },
        )
        for legacy_scene in (
            "车辆直行",
            "十字路口通行",
            "无保护左转",
            "辅路驶入、驶出",
            "左侧车道超车",
            "垂直车道泊车",
            "平行车道泊车",
            "异形车道泊车",
            "斜坡泊车",
        ):
            with self.subTest(legacy_scene=legacy_scene):
                self.assertFalse(Post19SceneController.supports(legacy_scene))

    def test_pedestrian_right_turn_yields_for_path_conflict(self):
        pedestrian = ObstacleObservation(
            id=1,
            kind="PEDESTRIAN",
            position=Vec2(18.0, 1.0),
        )
        current = observation(
            "有行人右转",
            x=10.0,
            speed=2.0,
            traffic_lights=(traffic_light(),),
            obstacles=(pedestrian,),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertEqual(command.throttle, 0.0)
        self.assertAlmostEqual(command.brake, 0.08)
        self.assertEqual(command.gear, "D")
        self.assertTrue(command.right_blinker_on)
        self.assertFalse(command.left_blinker_on)

    def test_pedestrian_right_turn_proceeds_when_pedestrian_is_clear(self):
        pedestrian = ObstacleObservation(
            id=1,
            kind="PEDESTRIAN",
            position=Vec2(18.0, 8.0),
        )
        current = observation(
            "有行人右转",
            x=10.0,
            speed=1.0,
            traffic_lights=(traffic_light(),),
            obstacles=(pedestrian,),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertGreater(command.throttle, 0.0)
        self.assertTrue(command.right_blinker_on)

    def test_pedestrian_right_turn_stops_for_red_light(self):
        current = observation(
            "有行人右转",
            x=18.0,
            speed=2.0,
            traffic_lights=(traffic_light(right="RED"),),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertEqual(command.throttle, 0.0)
        self.assertAlmostEqual(command.brake, 0.08)
        self.assertEqual(command.gear, "D")
        self.assertTrue(command.right_blinker_on)

    def test_parking_scenes_stop_at_platform_target(self):
        for scene_name in (
            "垂直车道泊车",
            "平行车道泊车",
            "异形车道泊车",
            "斜坡泊车",
        ):
            with self.subTest(scene_name=scene_name):
                current = observation(
                    scene_name,
                    x=19.95,
                    speed=0.05,
                    target=Vec2(20.0, 0.0),
                )
                controller = self.make_controller(current)

                command = controller.step(current)

                self.assertFalse(
                    Post19SceneController.supports(scene_name)
                )
                self.assertEqual(command.gear, "P")
                self.assertEqual(command.brake, 1.0)

    def test_parking_scenes_extend_route_and_use_parking_stop_profile(self):
        target = Vec2(20.0, 8.0)
        route = (Vec2(0.0, 0.0), Vec2(20.0, 0.0))
        for scene_name in (
            "垂直车道泊车",
            "平行车道泊车",
            "异形车道泊车",
            "斜坡泊车",
        ):
            with self.subTest(scene_name=scene_name):
                follower = FixedCommandFollower(ControlCommand())
                controller = SceneAwareController(follower)
                current = observation(
                    scene_name,
                    target=target,
                    route=route,
                )
                controller.reset(current)

                controller.step(current)

                self.assertEqual(
                    follower.last_observation.route[-1],
                    target,
                )
                self.assertEqual(follower.last_kwargs["stop_point"], target)
                self.assertEqual(
                    follower.last_kwargs["route_end_decel_mps2"],
                    1.2,
                )
                self.assertEqual(
                    follower.last_kwargs["stop_distance_tolerance_m"],
                    (
                        controller.config.slope_parking_stop_tolerance_m
                        if scene_name == "斜坡泊车"
                        else controller.config.parking_stop_tolerance_m
                    ),
                )

    def test_pedestrian_right_turn_uses_corner_throttle_guard(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.2, steering=-0.4)
        )
        current = observation(
            "有行人右转",
            x=10.0,
            speed=1.0,
            traffic_lights=(traffic_light(),),
        )
        controller = SceneAwareController(follower)
        controller.reset(current)

        command = controller.step(current)

        self.assertAlmostEqual(command.throttle, 0.025)
        self.assertTrue(command.right_blinker_on)

    def test_post19_route_extends_to_authoritative_target(self):
        target = Vec2(30.0, 0.0)
        follower = FixedCommandFollower(ControlCommand())
        current = observation(
            "有行人右转",
            route=(Vec2(0.0, 0.0), Vec2(10.0, 0.0)),
            target=target,
        )
        controller = SceneAwareController(follower)
        controller.reset(current)

        controller.step(current)

        self.assertEqual(
            follower.last_observation.route[-1],
            target,
        )

    def test_green_light_scene_holds_when_intersection_is_blocked(self):
        blocked_vehicle = ObstacleObservation(
            id=6,
            kind="CAR",
            position=Vec2(21.0, 0.0),
        )
        current = observation(
            "绿灯禁行",
            x=18.0,
            speed=1.0,
            traffic_lights=(traffic_light(straight="GREEN"),),
            obstacles=(blocked_vehicle,),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertEqual(command.throttle, 0.0)
        self.assertAlmostEqual(command.brake, 0.08)
        self.assertEqual(command.gear, "D")

    def test_green_light_blocked_parks_once_stopped(self):
        blocked_vehicle = ObstacleObservation(
            id=6,
            kind="CAR",
            position=Vec2(21.0, 0.0),
        )
        current = observation(
            "绿灯禁行",
            x=18.0,
            speed=0.05,
            traffic_lights=(traffic_light(straight="GREEN"),),
            obstacles=(blocked_vehicle,),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertEqual(command.throttle, 0.0)
        self.assertEqual(command.brake, 1.0)
        self.assertEqual(command.gear, "P")

    def test_green_light_scene_proceeds_when_intersection_is_clear(self):
        current = observation(
            "绿灯禁行",
            x=18.0,
            speed=1.0,
            traffic_lights=(traffic_light(straight="GREEN"),),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertGreater(command.throttle, 0.0)

    def test_green_light_scene_still_obeys_red_signal(self):
        current = observation(
            "绿灯禁行",
            x=18.0,
            speed=1.0,
            traffic_lights=(traffic_light(straight="RED"),),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertEqual(command.throttle, 0.0)
        self.assertAlmostEqual(command.brake, 0.08)
        self.assertEqual(command.gear, "D")

    def test_green_light_scene_ignores_moving_intersection_traffic(self):
        moving_vehicle = ObstacleObservation(
            id=6,
            kind="CAR",
            position=Vec2(21.0, 0.0),
            velocity_mps=Vec2(2.0, 0.0),
        )
        current = observation(
            "绿灯禁行",
            x=18.0,
            speed=1.0,
            traffic_lights=(traffic_light(straight="GREEN"),),
            obstacles=(moving_vehicle,),
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertGreater(command.throttle, 0.0)

    def test_merge_and_exit_follow_route_and_signal_turns(self):
        right_route = (
            Vec2(0.0, 0.0),
            Vec2(10.0, 0.0),
            Vec2(20.0, -10.0),
        )
        left_route = (
            Vec2(0.0, 0.0),
            Vec2(10.0, 0.0),
            Vec2(20.0, 10.0),
        )

        right_controller = self.make_controller(
            observation("车辆汇入", x=5.0, route=right_route)
        )
        right_command = right_controller.step(
            observation("车辆汇入", x=5.0, route=right_route)
        )
        left_controller = self.make_controller(
            observation("车辆切出", x=5.0, route=left_route)
        )
        left_command = left_controller.step(
            observation("车辆切出", x=5.0, route=left_route)
        )

        self.assertTrue(right_command.right_blinker_on)
        self.assertFalse(right_command.left_blinker_on)
        self.assertTrue(left_command.left_blinker_on)
        self.assertFalse(left_command.right_blinker_on)

    def test_merge_scene_stops_at_route_end(self):
        current = observation(
            "车辆汇入",
            x=49.95,
            speed=0.05,
        )
        controller = self.make_controller(current)

        command = controller.step(current)

        self.assertEqual(command.gear, "P")
        self.assertEqual(command.brake, 1.0)


if __name__ == "__main__":
    unittest.main()
