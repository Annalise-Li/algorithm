import unittest
from dataclasses import replace
from unittest.mock import Mock

from aic_drive.control.post19_scene_policy import (
    Post19SceneController,
    SUPPORTED_SCENES,
)
from aic_drive.control.pure_pursuit import PurePursuitConfig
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


class FixedFollower:
    config = PurePursuitConfig(max_speed_mps=8.33)
    _route_progress_index = 0

    def reset(self, observation):
        return None

    def step(self, observation, **kwargs):
        self.last_observation = observation
        self.last_kwargs = kwargs
        return ControlCommand(throttle=0.01)


def observation(
    scene_name,
    *,
    x=0.0,
    y=0.0,
    heading=0.0,
    speed=0.0,
    route=None,
    target=None,
    obstacles=(),
    traffic_lights=(),
):
    return Observation(
        timestamp_s=0.0,
        ego=EgoState(
            pose=Pose2D(x, y, heading),
            speed_mps=speed,
            length_m=4.0,
            width_m=1.8,
        ),
        route=route or (Vec2(x, y), Vec2(x + 30.0, y)),
        obstacles=obstacles,
        traffic_lights=traffic_lights,
        target_point=target,
        metadata={"scene_name": scene_name},
    )


class Post19ScenePolicyTests(unittest.TestCase):
    def test_supported_scene_set_is_explicit(self):
        self.assertEqual(
            set(SUPPORTED_SCENES),
            {
                "有行人右转",
                "垂直车道泊车",
                "平行车道泊车",
                "异形车道泊车",
                "斜坡泊车",
                "绿灯禁行",
                "车辆汇入",
                "车辆切出",
            },
        )
        self.assertFalse(Post19SceneController.supports("十字路口通行"))

    def test_post19_route_extends_to_authoritative_target(self):
        target = Vec2(35.0, 0.0)
        follower = FixedFollower()
        controller = SceneAwareController(follower)
        current = observation(
            "有行人右转",
            route=(Vec2(0.0, 0.0), Vec2(20.0, 0.0)),
            target=target,
        )
        controller.reset(current)

        controller.step(current)

        self.assertEqual(follower.last_observation.route[-1], target)

    def test_pedestrian_conflict_holds_right_turn(self):
        pedestrian = ObstacleObservation(
            id=1,
            kind="PEDESTRIAN",
            position=Vec2(6.0, 1.0),
        )
        light = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="RED",
            left_state="RED",
            right_state="GREEN",
        )
        controller = Post19SceneController()
        current = observation(
            "有行人右转",
            obstacles=(pedestrian,),
            traffic_lights=(light,),
        )

        command = controller.step(current, FixedFollower())

        self.assertEqual(command.throttle, 0.0)
        self.assertGreaterEqual(command.brake, 0.08)
        self.assertTrue(command.right_blinker_on)

    def test_green_light_blocks_when_intersection_is_occupied(self):
        blocked = ObstacleObservation(
            id=2,
            kind="CAR",
            position=Vec2(20.0, 0.0),
            length_m=4.0,
            width_m=1.8,
        )
        light = TrafficLightObservation(
            road_id="road-1",
            position=Vec2(20.0, 0.0),
            straight_state="GREEN",
            left_state="RED",
            right_state="RED",
        )
        controller = Post19SceneController()
        current = observation(
            "绿灯禁行",
            x=18.0,
            obstacles=(blocked,),
            traffic_lights=(light,),
        )

        command = controller.step(current, FixedFollower())

        self.assertEqual(command.throttle, 0.0)
        self.assertGreaterEqual(command.brake, 0.08)

    def test_parallel_parking_staging_stays_on_road_side(self):
        target = Vec2(-9.78, -2.84)
        slot = ObstacleObservation(
            id=-1,
            kind="PARKING_SLOT",
            position=target,
            heading_rad=-1.5707963267948966,
            length_m=5.5,
            width_m=2.5,
        )
        current = observation(
            "平行车道泊车",
            x=-6.618,
            y=14.866,
            obstacles=(slot,),
            target=target,
        )
        controller = Post19SceneController()

        stage = controller._parking_stage_pose(
            current,
            is_parallel=True,
        )

        self.assertIsNotNone(stage)
        self.assertGreater(stage.x, target.x)
        self.assertLess(stage.y, target.y)
        self.assertAlmostEqual(stage.heading, -1.5707963267948966)

    def test_perpendicular_parking_stages_at_slot_entrance(self):
        target = Vec2(-7.8, -0.12)
        slot = ObstacleObservation(
            id=-1,
            kind="PARKING_SLOT",
            position=target,
            heading_rad=0.0,
            length_m=5.5,
            width_m=2.5,
        )
        current = observation(
            "垂直车道泊车",
            x=-2.16,
            y=30.0,
            heading=-1.5707963267948966,
            obstacles=(slot,),
            target=target,
        )
        controller = Post19SceneController()

        stage = controller._parking_stage_pose(
            current,
            is_parallel=False,
        )

        self.assertIsNotNone(stage)
        self.assertGreater(stage.x, target.x)
        self.assertLess(stage.y, target.y - 3.0)
        goals = controller._parking_goal_poses(current)
        self.assertEqual(len(goals), 1)
        self.assertAlmostEqual(goals[0].heading, slot.heading_rad)

    def test_parking_planning_waits_until_vehicle_stops(self):
        target = Vec2(0.0, 0.0)
        slot = ObstacleObservation(
            id=-1,
            kind="PARKING_SLOT",
            position=target,
            heading_rad=0.0,
            length_m=5.5,
            width_m=2.5,
        )
        planner = Mock()
        planner.plan.return_value = None
        controller = Post19SceneController(planner=planner)
        moving = observation(
            "异形车道泊车",
            x=0.0,
            y=6.12,
            speed=2.0,
            obstacles=(slot,),
            target=target,
        )

        command = controller.step(moving, FixedFollower())

        planner.plan.assert_not_called()
        self.assertGreater(command.brake, 0.0)
        self.assertLessEqual(command.brake, 0.30)

        stopped = replace(
            moving,
            ego=replace(moving.ego, speed_mps=0.0),
        )
        controller.step(stopped, FixedFollower())

        planner.plan.assert_called()


if __name__ == "__main__":
    unittest.main()
