import unittest
from math import atan2, cos, sin

from aic_drive.control.pure_pursuit import (
    PurePursuitConfig,
    PurePursuitController,
)
from aic_drive.control.geometry import project_point_to_polyline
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
        pass

    def step(self, observation, **kwargs):
        self.last_observation = observation
        self.last_kwargs = kwargs
        return self.command


def _rectangle_corners(center, heading, length, width):
    forward = Vec2(cos(heading), sin(heading))
    left = Vec2(-forward.y, forward.x)
    corners = []
    for longitudinal, lateral in (
        (length / 2.0, width / 2.0),
        (length / 2.0, -width / 2.0),
        (-length / 2.0, -width / 2.0),
        (-length / 2.0, width / 2.0),
    ):
        corners.append(
            Vec2(
                center.x
                + forward.x * longitudinal
                + left.x * lateral,
                center.y
                + forward.y * longitudinal
                + left.y * lateral,
            )
        )
    return corners


def _rectangles_overlap(first, second):
    for polygon in (first, second):
        for index in range(4):
            start = polygon[index]
            end = polygon[(index + 1) % 4]
            axis = Vec2(-(end.y - start.y), end.x - start.x)
            first_projection = [
                axis.x * point.x + axis.y * point.y
                for point in first
            ]
            second_projection = [
                axis.x * point.x + axis.y * point.y
                for point in second
            ]
            if (
                max(first_projection) < min(second_projection)
                or max(second_projection) < min(first_projection)
            ):
                return False
    return True


def _route_intersects_car(path, car_position, car_heading, car_width):
    car_rectangle = _rectangle_corners(
        car_position,
        car_heading,
        4.0,
        car_width,
    )
    for index, point in enumerate(path):
        if index == 0:
            heading = atan2(
                path[1].y - point.y,
                path[1].x - point.x,
            )
        elif index == len(path) - 1:
            heading = atan2(
                point.y - path[index - 1].y,
                point.x - path[index - 1].x,
            )
        else:
            heading = atan2(
                path[index + 1].y - path[index - 1].y,
                path[index + 1].x - path[index - 1].x,
            )
        ego_rectangle = _rectangle_corners(
            point,
            heading,
            4.0,
            1.8,
        )
        if _rectangles_overlap(ego_rectangle, car_rectangle):
            return True
    return False


def observation(
    scene_name,
    gap=None,
    x=0.0,
    y=0.0,
    speed=0.0,
    target=None,
    lateral=None,
    timestamp=0.0,
    traffic_lights=(),
    route=None,
    stop_sign_lines=(),
    obstacles=(),
    width=0.0,
    heading=0.0,
):
    return Observation(
        timestamp_s=timestamp,
        ego=EgoState(
            pose=Pose2D(x=x, y=y, heading_rad=heading),
            speed_mps=speed,
            width_m=width,
        ),
        route=(
            (Vec2(0.0, 0.0), Vec2(50.0, 0.0))
            if route is None
            else route
        ),
        nearest_obstacle_distance_m=(
            None if gap is None else max(0.0, gap - 3.0)
        ),
        forward_obstacle_center_distance_m=gap,
        forward_obstacle_lateral_m=lateral,
        traffic_lights=traffic_lights,
        stop_sign_lines=stop_sign_lines,
        obstacles=obstacles,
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
        self.assertEqual(controller._scene_speed("限速行驶"), 5.0)
        self.assertEqual(controller._scene_speed("车辆变道"), 5.5)
        self.assertEqual(controller._scene_speed("环岛驶入、驶出"), 5.2)
        self.assertEqual(controller._scene_speed("左侧车道超车"), 5.5)
        self.assertEqual(controller._scene_speed("辅路驶入、驶出"), 4.5)
        self.assertEqual(controller._scene_speed("复杂路况超车"), 5.5)
        self.assertEqual(controller._scene_speed("上下坡驻车"), 3.5)
        self.assertEqual(controller._scene_speed("丁字路口通行"), 2.2)
        self.assertEqual(controller._scene_speed("十字路口通行"), 4.5)
        self.assertEqual(controller._scene_speed("无保护左转"), 3.2)

    def test_roundabout_caps_throttle_when_steering_is_high(self):
        for steering, expected_throttle in ((0.2, 0.4), (0.34, 0.025)):
            with self.subTest(steering=steering):
                follower = FixedCommandFollower(
                    ControlCommand(throttle=0.4, steering=steering)
                )
                controller = SceneAwareController(follower)
                controller.reset(observation("环岛驶入、驶出"))

                command = controller.step(observation("环岛驶入、驶出"))

                self.assertAlmostEqual(command.throttle, expected_throttle)
                self.assertAlmostEqual(command.steering, steering)

    def test_roundabout_throttle_stays_capped_until_steering_releases(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.4, steering=0.34)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("环岛驶入、驶出"))
        controller.step(observation("环岛驶入、驶出"))

        follower.command = ControlCommand(throttle=0.4, steering=0.2)
        still_capped = controller.step(observation("环岛驶入、驶出"))
        follower.command = ControlCommand(throttle=0.4, steering=0.05)
        released = controller.step(observation("环岛驶入、驶出"))

        self.assertAlmostEqual(still_capped.throttle, 0.025)
        self.assertAlmostEqual(released.throttle, 0.4)

    def test_lane_change_scene_uses_right_signal(self):
        controller = self.make_controller()

        command = controller.step(observation("车辆变道", timestamp=1.0))

        self.assertTrue(command.right_blinker_on)
        self.assertFalse(command.left_blinker_on)

    def test_overtake_scene_shifts_left_and_signals(self):
        controller = self.make_controller()
        first = controller.step(
            observation(
                "左侧车道超车",
                gap=10.0,
                lateral=0.2,
                timestamp=3.1,
            )
        )
        second = controller.step(
            observation(
                "左侧车道超车",
                gap=10.0,
                lateral=0.2,
                timestamp=4.1,
            )
        )

        self.assertTrue(controller._overtake_active)
        self.assertTrue(first.left_blinker_on)
        self.assertTrue(second.left_blinker_on)
        self.assertGreater(second.steering, 0.0)

    def test_complex_overtake_escalates_to_next_clear_lane_when_blocked(self):
        controller = self.make_controller()
        controller.step(
            observation(
                "复杂路况超车",
                gap=25.0,
                lateral=0.0,
                timestamp=0.0,
            )
        )
        controller.step(
            observation(
                "复杂路况超车",
                gap=5.0,
                lateral=0.2,
                timestamp=10.0,
            )
        )
        later = observation(
            "复杂路况超车",
            gap=5.0,
            lateral=0.2,
            timestamp=12.0,
        )

        lane_offset = controller._complex_overtake_lane_offset(
            later,
            "复杂路况超车",
        )

        self.assertAlmostEqual(lane_offset, 6.0)

    def test_complex_overtake_waits_for_stable_clear_corridor(self):
        controller = self.make_controller()
        controller.step(
            observation(
                "复杂路况超车",
                gap=10.0,
                lateral=0.0,
                timestamp=0.0,
            )
        )
        for timestamp in (6.0, 6.2):
            controller.step(
                observation(
                    "复杂路况超车",
                    gap=None,
                    lateral=None,
                    timestamp=timestamp,
                )
            )

        self.assertIsNone(controller._overtake_return_started_s)
        controller.step(
            observation(
                "复杂路况超车",
                gap=None,
                lateral=None,
                timestamp=6.6,
            )
        )

        self.assertIsNotNone(controller._overtake_return_started_s)

    def test_overtake_does_not_return_when_lead_leaves_forward_corridor(self):
        controller = self.make_controller()
        controller.step(
            observation(
                "左侧车道超车",
                gap=10.0,
                lateral=0.2,
                timestamp=3.1,
            )
        )
        still_blocked = controller.step(
            observation(
                "左侧车道超车",
                gap=8.0,
                lateral=3.8,
                timestamp=9.0,
            )
        )
        self.assertIsNone(controller._overtake_return_started_s)
        hidden_by_lane_change = controller.step(
            observation(
                "左侧车道超车",
                gap=None,
                lateral=None,
                timestamp=10.0,
            )
        )
        self.assertIsNone(controller._overtake_return_started_s)
        still_blocked_near_route_end = controller.step(
            observation(
                "左侧车道超车",
                gap=8.0,
                lateral=3.8,
                x=40.0,
                timestamp=11.0,
            )
        )
        self.assertIsNone(controller._overtake_return_started_s)
        clear_near_route_end = controller.step(
            observation(
                "左侧车道超车",
                gap=None,
                lateral=None,
                x=40.0,
                timestamp=12.0,
            )
        )

        self.assertFalse(still_blocked.left_blinker_on)
        self.assertFalse(still_blocked.right_blinker_on)
        self.assertFalse(hidden_by_lane_change.left_blinker_on)
        self.assertFalse(hidden_by_lane_change.right_blinker_on)
        self.assertFalse(still_blocked_near_route_end.right_blinker_on)
        self.assertIsNotNone(controller._overtake_return_started_s)
        self.assertTrue(clear_near_route_end.right_blinker_on)

    def test_overtake_scene_does_not_brake_for_route_end(self):
        controller = self.make_controller()

        command = controller.step(
            observation("左侧车道超车", x=49.95, speed=2.0)
        )

        self.assertEqual(command.gear, "D")
        self.assertGreater(command.throttle, 0.0)

    def test_overtake_holds_lane_at_route_end_until_return_is_clear(self):
        controller = self.make_controller()

        blocked = controller._overtake_offset(
            elapsed_s=10.0,
            remaining_m=5.0,
            return_elapsed_s=None,
            lane_offset=4.0,
        )
        returning = controller._overtake_offset(
            elapsed_s=10.0,
            remaining_m=5.0,
            return_elapsed_s=0.0,
            lane_offset=4.0,
        )

        self.assertAlmostEqual(blocked, 4.0)
        self.assertLess(returning, 4.0)

    def test_complex_overtake_return_scales_with_lane_offset(self):
        controller = self.make_controller()

        offset = controller._overtake_offset(
            elapsed_s=10.0,
            remaining_m=20.0,
            return_elapsed_s=1.0,
            lane_offset=10.0,
        )

        self.assertAlmostEqual(offset, 8.0)

    def test_overtake_return_caps_throttle(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.2, steering=-0.4)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("左侧车道超车"))
        controller._overtake_active = True
        controller._overtake_started_s = 0.0
        controller._overtake_return_started_s = 0.0

        command = controller.step(
            observation(
                "左侧车道超车",
                gap=None,
                x=40.0,
                timestamp=1.0,
            )
        )

        self.assertAlmostEqual(command.throttle, 0.025)
        self.assertTrue(command.right_blinker_on)

    def test_parking_scene_uses_target_point_and_parks(self):
        controller = self.make_controller()

        before_compensated_target = controller.step(
            observation(
                "上下坡驻车",
                x=19.95,
                speed=0.05,
                target=Vec2(20.0, 0.0),
            )
        )
        command = controller.step(
            observation(
                "上下坡驻车",
                x=20.17,
                speed=0.05,
                target=Vec2(20.0, 0.0),
            )
        )

        self.assertEqual(before_compensated_target.gear, "P")
        self.assertEqual(command.gear, "P")
        self.assertEqual(command.brake, 1.0)

    def test_parking_route_extends_to_target_point(self):
        follower = FixedCommandFollower(ControlCommand())
        controller = SceneAwareController(follower)
        controller.reset(observation("上下坡驻车"))
        target = Vec2(20.0, 8.0)

        controller.step(
            observation(
                "上下坡驻车",
                x=0.0,
                target=target,
                route=(Vec2(0.0, 0.0), Vec2(20.0, 0.0)),
            )
        )

        self.assertEqual(follower.last_observation.route[-1], target)
        self.assertEqual(len(follower.last_observation.route), 3)

        controller.step(
            observation(
                "上下坡驻车",
                x=19.0,
                y=7.8,
                target=target,
                route=(Vec2(0.0, 0.0), Vec2(20.0, 0.0)),
            )
        )

        self.assertEqual(
            follower.last_observation.route[:2],
            (Vec2(19.0, 7.8), Vec2(20.0, 8.0)),
        )
        self.assertGreater(len(follower.last_observation.route), 2)

    def test_parking_route_offsets_around_recorded_front_cars(self):
        cases = (
            (
                "平行车道泊车",
                Vec2(-8.814, 8.36),
                Vec2(-9.78, -2.84),
                Vec2(-9.78, 3.79),
                -1.5708,
                1.81,
            ),
            (
                "异形车道泊车",
                Vec2(-8.394, 5.233),
                Vec2(-8.48, -2.04),
                Vec2(-8.48, 0.56),
                -0.3723,
                1.81,
            ),
        )
        for (
            scene_name,
            start,
            target,
            car_position,
            car_heading,
            car_width,
        ) in cases:
            with self.subTest(target=target):
                parked_car = ObstacleObservation(
                    id=1,
                    kind="CAR",
                    position=car_position,
                    heading_rad=car_heading,
                    width_m=car_width,
                )
                follower = FixedCommandFollower(ControlCommand())
                controller = SceneAwareController(follower)
                current = observation(
                    scene_name,
                    x=start.x,
                    y=start.y,
                    heading=-1.68,
                    width=1.8,
                    target=target,
                    route=(start, target),
                    obstacles=(parked_car,),
                )
                controller.reset(current)

                controller.step(current)

                generated_route = follower.last_observation.route
                self.assertNotEqual(generated_route, (start, target))
                self.assertGreater(len(generated_route), 2)
                self.assertEqual(generated_route[-1], target)
                self.assertFalse(
                    _route_intersects_car(
                        generated_route,
                        car_position,
                        car_heading,
                        car_width,
                    )
                )

    def test_parking_route_maintains_clearance_when_target_is_beyond_car(self):
        start = Vec2(0.0, 0.0)
        target = Vec2(0.0, -20.0)
        car_position = Vec2(0.0, -5.0)
        parked_car = ObstacleObservation(
            id=1,
            kind="CAR",
            position=car_position,
            width_m=1.8,
        )
        follower = FixedCommandFollower(ControlCommand())
        controller = SceneAwareController(follower)
        current = observation(
            "平行车道泊车",
            heading=-1.5707963267948966,
            width=1.8,
            target=target,
            route=(start, target),
            obstacles=(parked_car,),
        )
        controller.reset(current)

        controller.step(current)

        projection = project_point_to_polyline(
            car_position,
            follower.last_observation.route,
        )
        required_clearance = (
            (1.8 + 1.8) / 2.0
            + controller.config.parking_avoidance_margin_m
        )
        self.assertIsNotNone(projection)
        self.assertGreaterEqual(
            projection.distance_m,
            required_clearance,
        )

    def test_slope_parking_compensates_for_short_stop(self):
        controller = self.make_controller()
        target = Vec2(0.0, -80.0)
        obs = observation(
            "上下坡驻车",
            x=0.0,
            y=-79.6,
            target=target,
        )

        stop_point = controller._parking_stop_point(obs, target)

        self.assertIsNotNone(stop_point)
        self.assertAlmostEqual(stop_point.y, -80.4)

    def test_slope_parking_uses_grade_capable_control_profile(self):
        follower = FixedCommandFollower(ControlCommand())
        controller = SceneAwareController(follower)
        current = observation(
            "斜坡泊车",
            x=0.0,
            y=30.0,
            target=Vec2(-10.0, -2.0),
            route=(Vec2(0.0, 30.0), Vec2(-10.0, -2.0)),
        )
        controller.reset(current)

        controller.step(current)

        self.assertAlmostEqual(
            follower.last_kwargs["target_speed_mps"],
            controller.config.slope_parking_speed_mps,
        )
        self.assertAlmostEqual(
            follower.last_kwargs["curvature_lookahead_m"],
            controller.config.slope_parking_curve_lookahead_m,
        )
        self.assertAlmostEqual(
            follower.last_kwargs["max_throttle"],
            controller.config.slope_parking_max_throttle,
        )
        self.assertAlmostEqual(
            follower.last_kwargs["curve_max_throttle"],
            controller.config.slope_parking_curve_max_throttle,
        )
        self.assertAlmostEqual(
            follower.last_kwargs["stop_distance_tolerance_m"],
            controller.config.slope_parking_stop_tolerance_m,
        )

    def test_parking_latches_park_after_reaching_target(self):
        controller = self.make_controller()
        target = Vec2(20.0, 0.0)

        reached = controller.step(
            observation(
                "上下坡驻车",
                x=20.01,
                speed=0.05,
                target=target,
            )
        )
        repeated = controller.step(
            observation(
                "上下坡驻车",
                x=19.0,
                speed=0.5,
                target=target,
            )
        )

        self.assertEqual(reached.gear, "P")
        self.assertEqual(repeated.gear, "P")
        self.assertEqual(repeated.brake, 1.0)

    def test_t_junction_uses_corner_throttle_guard(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.2, steering=-0.4)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("丁字路口通行"))

        command = controller.step(
            observation(
                "丁字路口通行",
                speed=1.5,
            )
        )

        self.assertAlmostEqual(command.throttle, 0.0)

    def test_t_junction_creeps_when_turn_stalls(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.0, steering=-0.4)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("丁字路口通行"))

        command = controller.step(
            observation(
                "丁字路口通行",
                speed=0.0,
            )
        )

        self.assertAlmostEqual(command.throttle, 0.005)

    def test_t_junction_limits_maximum_steering(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.0, steering=-1.0)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("丁字路口通行"))

        command = controller.step(
            observation(
                "丁字路口通行",
                speed=1.5,
            )
        )

        self.assertAlmostEqual(command.steering, -0.8)

    def test_t_junction_limits_normal_throttle(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.2, steering=0.2)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("丁字路口通行"))

        command = controller.step(
            observation(
                "丁字路口通行",
                speed=1.5,
            )
        )

        self.assertAlmostEqual(command.throttle, 0.005)

    def test_crossroad_stops_for_red_light(self):
        controller = self.make_controller()
        light = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="RED",
            left_state="GREEN",
            right_state="GREEN",
        )

        command = controller.step(
            observation(
                "十字路口通行",
                x=18.0,
                speed=3.0,
                traffic_lights=(light,),
            )
        )

        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertLessEqual(command.brake, 0.4)

    def test_crossroad_predicts_green_ending_before_stop_line(self):
        controller = self.make_controller()
        light = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="GREEN",
            left_state="RED",
            right_state="RED",
            straight_remaining_s=0.5,
            stop_line=Vec2(20.0, 0.0),
        )

        command = controller.step(
            observation(
                "十字路口通行",
                x=18.0,
                speed=3.0,
                traffic_lights=(light,),
            )
        )

        self.assertGreater(command.brake, 0.0)
        self.assertLess(command.throttle, 0.1)

    def test_crossroad_holds_with_park_once_stopped(self):
        controller = self.make_controller()
        light = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="RED",
            left_state="RED",
            right_state="RED",
            stop_line=Vec2(20.0, 0.0),
        )

        command = controller.step(
            observation(
                "十字路口通行",
                x=18.0,
                speed=0.05,
                traffic_lights=(light,),
            )
        )

        self.assertEqual(command.gear, "P")
        self.assertEqual(command.brake, 1.0)

    def test_unprotected_left_uses_green_left_arrow_and_signal(self):
        controller = self.make_controller()
        light = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="RED",
            left_state="GREEN",
            right_state="RED",
        )

        command = controller.step(
            observation(
                "无保护左转",
                x=18.0,
                speed=2.0,
                traffic_lights=(light,),
            )
        )

        self.assertTrue(command.left_blinker_on)
        self.assertGreater(command.throttle, 0.0)

    def test_t_junction_uses_upcoming_turn_light_state(self):
        controller = self.make_controller()
        light = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="GREEN",
            left_state="RED",
            right_state="GREEN",
        )

        command = controller.step(
            observation(
                "丁字路口通行",
                x=19.0,
                speed=2.0,
                traffic_lights=(light,),
                route=(
                    Vec2(0.0, 0.0),
                    Vec2(20.0, 0.0),
                    Vec2(25.0, 5.0),
                ),
            )
        )

        self.assertEqual(command.throttle, 0.0)
        self.assertGreater(command.brake, 0.0)
        self.assertLessEqual(command.brake, 0.4)
        self.assertTrue(command.left_blinker_on)

    def test_crossroad_launches_gently_after_light_hold(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.4, steering=0.0)
        )
        controller = SceneAwareController(follower)
        red = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="RED",
            left_state="RED",
            right_state="RED",
            straight_remaining_s=2.0,
            stop_line=Vec2(20.0, 0.0),
        )
        green = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="GREEN",
            left_state="RED",
            right_state="RED",
            straight_remaining_s=10.0,
            stop_line=Vec2(20.0, 0.0),
        )
        controller.reset(observation("十字路口通行"))
        held = controller.step(
            observation(
                "十字路口通行",
                x=19.3,
                speed=0.05,
                traffic_lights=(red,),
            )
        )
        launched = controller.step(
            observation(
                "十字路口通行",
                x=19.3,
                speed=0.05,
                traffic_lights=(green,),
            )
        )

        self.assertEqual(held.gear, "P")
        self.assertAlmostEqual(launched.throttle, 0.005)

    def test_crossroad_limits_normal_throttle(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.2, steering=0.0)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("十字路口通行"))

        command = controller.step(
            observation(
                "十字路口通行",
                speed=1.5,
            )
        )

        self.assertAlmostEqual(command.throttle, 0.005)

    def test_crossroad_releases_normal_throttle_above_launch_speed(self):
        follower = FixedCommandFollower(
            ControlCommand(throttle=0.2, steering=0.0)
        )
        controller = SceneAwareController(follower)
        controller.reset(observation("十字路口通行"))

        command = controller.step(
            observation(
                "十字路口通行",
                speed=2.5,
            )
        )

        self.assertAlmostEqual(command.throttle, 0.02)

    def test_stop_sign_holds_once_then_releases(self):
        controller = self.make_controller()
        stop_line = (Vec2(20.0, 0.0),)
        held = controller.step(
            observation(
                "丁字路口通行",
                x=19.0,
                speed=0.05,
                stop_sign_lines=stop_line,
                timestamp=0.0,
            )
        )
        released = controller.step(
            observation(
                "丁字路口通行",
                x=19.0,
                speed=0.05,
                stop_sign_lines=stop_line,
                timestamp=1.1,
            )
        )

        self.assertEqual(held.throttle, 0.0)
        self.assertGreaterEqual(held.brake, 0.8)
        self.assertGreater(released.throttle, 0.0)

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
