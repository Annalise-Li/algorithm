import math
import unittest
from dataclasses import replace

from aic_drive.control.parking_planner import (
    HybridAStarConfig,
    ParkingPathFollower,
    ParkingPathPoint,
    ParkingPlan,
    ParkingPlanner,
    PlannerPose,
)
from aic_drive.domain import (
    EgoState,
    Observation,
    ObstacleObservation,
    Pose2D,
    Vec2,
)


def simulate_follower(plan, observation, max_steps=2000):
    follower = ParkingPathFollower(plan)
    state = observation
    command = None
    for _ in range(max_steps):
        command = follower.step(state)
        acceleration = (
            command.throttle * 2.5
            - command.brake * 5.0
        )
        speed = max(
            0.0,
            state.ego.speed_mps + acceleration * 0.1,
        )
        direction = -1.0 if command.gear == "R" else 1.0
        heading = (
            state.ego.pose.heading_rad
            + direction
            * speed
            / 2.7
            * math.tan(command.steering * 0.6)
            * 0.1
        )
        pose = Pose2D(
            state.ego.pose.x
            + direction * speed * math.cos(heading) * 0.1,
            state.ego.pose.y
            + direction * speed * math.sin(heading) * 0.1,
            heading,
        )
        state = replace(
            state,
            timestamp_s=state.timestamp_s + 0.1,
            ego=EgoState(
                pose=pose,
                speed_mps=speed,
                acceleration_mps2=acceleration,
            ),
        )
        if command.gear == "P":
            break
    return state, command


class ParkingPlannerTests(unittest.TestCase):
    @staticmethod
    def _observation_for_scenario(
        *,
        scene_name,
        start,
        heading,
        target,
        slot_heading,
        obstacles,
    ):
        return Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(start.x, start.y, heading),
                speed_mps=0.0,
                length_m=4.814,
                width_m=2.18,
            ),
            route=(start, target),
            obstacles=tuple(obstacles),
            target_point=target,
            metadata={"scene_name": scene_name},
        )

    def test_parallel_parking_uses_real_obstacle_geometry(self):
        start = Vec2(-6.618, 14.866)
        target = Vec2(-9.78, -2.84)
        observation = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(
                    x=start.x,
                    y=start.y,
                    heading_rad=-1.6904735536041477,
                ),
                speed_mps=0.0,
                length_m=4.0,
                width_m=1.8,
            ),
            route=(start, target),
            obstacles=(
                ObstacleObservation(
                    id=1,
                    kind="CAR",
                    position=Vec2(-9.78, 3.79),
                    heading_rad=-math.pi / 2.0,
                    length_m=4.0,
                    width_m=1.81,
                ),
                ObstacleObservation(
                    id=2,
                    kind="CAR",
                    position=Vec2(-9.78, -8.97),
                    heading_rad=-math.pi / 2.0,
                    length_m=4.0,
                    width_m=1.69,
                ),
                ObstacleObservation(
                    id=-1,
                    kind="PARKING_SLOT",
                    position=target,
                    heading_rad=-math.pi / 2.0,
                    length_m=5.5,
                    width_m=2.5,
                ),
            ),
            target_point=target,
            metadata={"scene_name": "平行车道泊车"},
        )
        goal = PlannerPose(target.x, target.y, -math.pi / 2.0)

        plan = ParkingPlanner().plan(observation, goal)

        self.assertIsNotNone(plan)
        self.assertLessEqual(
            plan.points[-1].pose.x,
            target.x + 0.5,
        )
        final_state, command = simulate_follower(plan, observation)
        self.assertEqual(
            command.gear,
            "P",
            msg=(
                f"final pose=({final_state.ego.pose.x:.3f}, "
                f"{final_state.ego.pose.y:.3f}, "
                f"{final_state.ego.pose.heading_rad:.3f}), "
                f"speed={final_state.ego.speed_mps:.3f}, "
                f"plan_gear={command.gear}"
            ),
        )
        self.assertLess(
            math.hypot(
                final_state.ego.pose.x - goal.x,
                final_state.ego.pose.y - goal.y,
            ),
            0.7,
        )

    def test_follower_switches_to_reverse_at_cusp(self):
        points = (
            ParkingPathPoint(
                PlannerPose(0.0, 0.0, 0.0),
                "D",
                0.0,
                0.0,
            ),
            ParkingPathPoint(
                PlannerPose(0.0, -1.0, 0.0),
                "D",
                0.0,
                1.0,
            ),
            ParkingPathPoint(
                PlannerPose(0.0, -2.0, 0.0),
                "R",
                0.0,
                2.0,
            ),
            ParkingPathPoint(
                PlannerPose(0.0, -3.0, 0.0),
                "R",
                0.0,
                3.0,
            ),
        )
        plan = ParkingPlan(points, 1.0, 1.0, 1)
        observation = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(0.0, 0.0, 0.0),
                speed_mps=0.0,
                length_m=4.0,
                width_m=1.8,
            ),
        )
        follower = ParkingPathFollower(plan)

        first = follower.step(observation)
        follower._segment_progress_m = 2.1
        observation = replace(
            observation,
            ego=replace(
                observation.ego,
                pose=Pose2D(0.0, -2.0, 0.0),
            ),
        )
        shifted = follower.step(observation)

        self.assertEqual(first.gear, "D")
        self.assertEqual(shifted.gear, "R")
        self.assertAlmostEqual(shifted.throttle, 0.012)

    def test_reverse_launch_exits_on_position_progress_without_speed(self):
        points = (
            ParkingPathPoint(
                PlannerPose(0.0, 0.0, 0.0),
                "D",
                0.0,
                0.0,
            ),
            ParkingPathPoint(
                PlannerPose(-0.2, 0.0, 0.0),
                "R",
                0.0,
                0.2,
            ),
            ParkingPathPoint(
                PlannerPose(-0.4, 0.05, 0.1),
                "R",
                -0.5,
                0.4,
            ),
            ParkingPathPoint(
                PlannerPose(-0.6, 0.15, 0.2),
                "R",
                -0.5,
                0.6,
            ),
        )
        follower = ParkingPathFollower(ParkingPlan(points, 0.6, 0.0, 1))
        first = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(0.0, 0.0, 0.0),
                speed_mps=0.0,
            ),
        )
        moved = replace(
            first,
            ego=replace(
                first.ego,
                pose=Pose2D(-0.25, 0.0, 0.0),
                speed_mps=0.0,
            ),
        )

        follower.step(first)
        command = follower.step(moved)

        self.assertEqual(command.gear, "R")
        self.assertFalse(follower._launching)
        self.assertNotEqual(command.steering, 0.0)

    def test_follower_brakes_when_path_error_is_excessive(self):
        points = (
            ParkingPathPoint(
                PlannerPose(0.0, 0.0, 0.0),
                "D",
                0.0,
                0.0,
            ),
            ParkingPathPoint(
                PlannerPose(-0.2, 0.0, 0.0),
                "R",
                0.0,
                0.2,
            ),
            ParkingPathPoint(
                PlannerPose(-0.4, 0.0, 0.0),
                "R",
                0.0,
                0.4,
            ),
        )
        follower = ParkingPathFollower(
            ParkingPlan(points, 0.4, 0.0, 1)
        )
        observation = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(-2.0, 0.0, 0.0),
                speed_mps=2.0,
            ),
        )

        command = follower.step(observation)

        self.assertEqual(command.gear, "D")
        self.assertEqual(command.brake, 1.0)

    def test_parallel_parking_starts_after_slot_on_road_side(self):
        stage = Vec2(-6.151, -8.458)
        target = Vec2(-9.78, -2.84)
        observation_at_stage = Observation(
            timestamp_s=0.0,
            ego=EgoState(
                pose=Pose2D(
                    x=stage.x,
                    y=stage.y,
                    heading_rad=-math.pi / 2.0,
                ),
                speed_mps=0.0,
                length_m=4.814,
                width_m=2.18,
            ),
            route=(stage, target),
            obstacles=(
                ObstacleObservation(
                    id=1,
                    kind="CAR",
                    position=Vec2(-9.78, 3.79),
                    heading_rad=-math.pi / 2.0,
                    length_m=4.0,
                    width_m=1.81,
                ),
                ObstacleObservation(
                    id=2,
                    kind="CAR",
                    position=Vec2(-9.78, -8.97),
                    heading_rad=-math.pi / 2.0,
                    length_m=4.0,
                    width_m=1.69,
                ),
                ObstacleObservation(
                    id=-1,
                    kind="PARKING_SLOT",
                    position=target,
                    heading_rad=-math.pi / 2.0,
                    length_m=5.5,
                    width_m=2.5,
                ),
            ),
            target_point=target,
            metadata={"scene_name": "平行车道泊车"},
        )

        plan = ParkingPlanner(
            HybridAStarConfig(max_expansions=14000)
        ).plan(
            observation_at_stage,
            PlannerPose(target.x, target.y, -math.pi / 2.0),
        )

        self.assertIsNotNone(plan)
        self.assertGreater(plan.reversed_distance_m, 0.5)
        reverse_points = [
            point
            for point in plan.points
            if point.gear == "R"
        ]
        self.assertTrue(reverse_points)
        self.assertGreater(reverse_points[0].pose.y, stage.y)
        final_state, command = simulate_follower(
            plan,
            observation_at_stage,
        )
        self.assertEqual(
            command.gear,
            "P",
            msg=(
                f"final pose=({final_state.ego.pose.x:.3f}, "
                f"{final_state.ego.pose.y:.3f}, "
                f"{final_state.ego.pose.heading_rad:.3f}), "
                f"speed={final_state.ego.speed_mps:.3f}"
            ),
        )
        self.assertLess(
            math.hypot(
                final_state.ego.pose.x - target.x,
                final_state.ego.pose.y - target.y,
            ),
            0.5,
            msg=(
                f"final pose=({final_state.ego.pose.x:.3f}, "
                f"{final_state.ego.pose.y:.3f}, "
                f"{final_state.ego.pose.heading_rad:.3f}), "
                f"plan end={plan.points[-1].pose}"
            ),
        )

    def test_perpendicular_parking_reaches_slot_from_road(self):
        start = Vec2(-2.144, -3.97)
        target = Vec2(-7.8, -0.12)
        slot_heading = 0.0
        current = self._observation_for_scenario(
            scene_name="垂直车道泊车",
            start=start,
            heading=-math.pi / 2.0,
            target=target,
            slot_heading=slot_heading,
            obstacles=(
                ObstacleObservation(
                    1,
                    "CAR",
                    Vec2(-8.37, 3.03),
                    slot_heading,
                    4.0,
                    1.81,
                ),
                ObstacleObservation(
                    2,
                    "CAR",
                    Vec2(-8.37, -3.05),
                    slot_heading,
                    4.0,
                    1.69,
                ),
                ObstacleObservation(
                    -1,
                    "PARKING_SLOT",
                    target,
                    slot_heading,
                    5.5,
                    2.5,
                ),
            ),
        )
        plan = ParkingPlanner(
            HybridAStarConfig(max_expansions=14000)
        ).plan(
            current,
            PlannerPose(target.x, target.y, slot_heading),
        )

        self.assertIsNotNone(plan)
        self.assertGreater(plan.reversed_distance_m, 0.5)
        reverse_point = next(
            point
            for point in plan.points
            if point.gear == "R"
        )
        self.assertLess(reverse_point.pose.y, -4.5)
        final_state, command = simulate_follower(plan, current)
        self.assertEqual(command.gear, "P")
        self.assertLess(
            math.hypot(
                final_state.ego.pose.x - target.x,
                final_state.ego.pose.y - target.y,
            ),
            0.6,
        )

    def test_irregular_parking_reaches_slot_heading(self):
        start = Vec2(-8.41, 5.11)
        target = Vec2(-8.48, -2.04)
        slot_heading = -0.3722787294503905
        current = self._observation_for_scenario(
            scene_name="异形车道泊车",
            start=start,
            heading=-1.73,
            target=target,
            slot_heading=slot_heading,
            obstacles=(
                ObstacleObservation(
                    1,
                    "CAR",
                    Vec2(-8.48, 0.56),
                    slot_heading,
                    4.0,
                    1.81,
                ),
                ObstacleObservation(
                    2,
                    "CAR",
                    Vec2(-8.48, -4.61),
                    slot_heading,
                    4.0,
                    1.69,
                ),
                ObstacleObservation(
                    -1,
                    "PARKING_SLOT",
                    target,
                    slot_heading,
                    5.5,
                    2.5,
                ),
            ),
        )
        plan = ParkingPlanner(
            HybridAStarConfig(max_expansions=14000)
        ).plan(
            current,
            PlannerPose(target.x, target.y, slot_heading),
        )

        self.assertIsNotNone(plan)
        final_state, command = simulate_follower(plan, current)
        self.assertEqual(command.gear, "P")
        self.assertLess(
            math.hypot(
                final_state.ego.pose.x - target.x,
                final_state.ego.pose.y - target.y,
            ),
            0.6,
        )

    def test_slope_parking_uses_parallel_reverse_staging(self):
        stage = Vec2(-6.35, -8.597)
        target = Vec2(-10.09, -2.84)
        current = self._observation_for_scenario(
            scene_name="斜坡泊车",
            start=stage,
            heading=-math.pi / 2.0,
            target=target,
            slot_heading=-math.pi / 2.0,
            obstacles=(
                ObstacleObservation(
                    1,
                    "CAR",
                    Vec2(-9.78, 3.79),
                    -math.pi / 2.0,
                    4.0,
                    1.81,
                ),
                ObstacleObservation(
                    2,
                    "CAR",
                    Vec2(-9.78, -8.97),
                    -math.pi / 2.0,
                    4.0,
                    1.69,
                ),
                ObstacleObservation(
                    -1,
                    "PARKING_SLOT",
                    target,
                    -math.pi / 2.0,
                    5.5,
                    2.5,
                ),
            ),
        )
        plan = ParkingPlanner(
            HybridAStarConfig(max_expansions=14000)
        ).plan(
            current,
            PlannerPose(target.x, target.y, -math.pi / 2.0),
        )

        self.assertIsNotNone(plan)
        self.assertGreater(plan.reversed_distance_m, 0.5)
        final_state, command = simulate_follower(plan, current)
        self.assertEqual(command.gear, "P")
        self.assertLess(
            math.hypot(
                final_state.ego.pose.x - target.x,
                final_state.ego.pose.y - target.y,
            ),
            0.5,
            msg=(
                f"slope final pose=({final_state.ego.pose.x:.3f}, "
                f"{final_state.ego.pose.y:.3f}, "
                f"{final_state.ego.pose.heading_rad:.3f}), "
                f"plan end={plan.points[-1].pose}"
            ),
        )


if __name__ == "__main__":
    unittest.main()
