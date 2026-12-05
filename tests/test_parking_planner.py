import math
import unittest
from dataclasses import replace

from aic_drive.control.parking_planner import (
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
        self.assertEqual(command.gear, "P")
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


if __name__ == "__main__":
    unittest.main()
