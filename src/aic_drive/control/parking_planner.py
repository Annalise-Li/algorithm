from __future__ import annotations

import heapq
from dataclasses import dataclass
from math import atan, atan2, ceil, cos, hypot, pi, sin, tan

from aic_drive.domain import ControlCommand, Observation, Vec2

_NON_PHYSICAL_OBSTACLE_KINDS = {
    "PARKING_SLOT",
    "ROAD_MARK",
    "SPEED_LIMIT_SIGN",
    "TRAFFIC_LIGHT",
    "TRAFFIC_SIGN",
}


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _normalize_angle(angle: float) -> float:
    return (angle + pi) % (2.0 * pi) - pi


@dataclass(frozen=True)
class PlannerPose:
    x: float
    y: float
    heading: float


@dataclass(frozen=True)
class ParkingPathPoint:
    pose: PlannerPose
    gear: str
    steering: float
    cost: float


@dataclass(frozen=True)
class ParkingPlan:
    points: tuple[ParkingPathPoint, ...]
    reversed_distance_m: float
    forward_distance_m: float
    gear_changes: int


@dataclass(frozen=True)
class HybridAStarConfig:
    xy_resolution_m: float = 0.9
    heading_resolution_rad: float = pi / 10.0
    step_m: float = 1.4
    arc_sample_m: float = 0.2
    wheelbase_m: float = 2.7
    max_steering_rad: float = 0.6
    vehicle_length_m: float = 4.0
    vehicle_width_m: float = 1.8
    obstacle_margin_m: float = 0.25
    goal_xy_tolerance_m: float = 0.30
    goal_heading_tolerance_rad: float = 0.20
    max_expansions: int = 14000
    reverse_penalty: float = 1.35
    direction_change_penalty: float = 3.0
    heading_heuristic_weight: float = 1.2
    route_corridor_m: float = 9.0


class ParkingPlanner:
    def __init__(self, config: HybridAStarConfig | None = None) -> None:
        self.config = config or HybridAStarConfig()

    def plan(
        self,
        observation: Observation,
        goal_pose: PlannerPose,
    ) -> ParkingPlan | None:
        start = PlannerPose(
            observation.ego.pose.x,
            observation.ego.pose.y,
            observation.ego.pose.heading_rad,
        )
        config = self.config
        obstacle_rectangles = self._obstacle_rectangles(observation)
        route = observation.route
        min_x = min(start.x, goal_pose.x) - 20.0
        max_x = max(start.x, goal_pose.x) + 20.0
        min_y = min(start.y, goal_pose.y) - 20.0
        max_y = max(start.y, goal_pose.y) + 20.0

        nodes = [
            {
                "pose": start,
                "parent": -1,
                "cost": 0.0,
                "gear": "D",
                "steering": 0.0,
                "direction": 0,
            }
        ]
        open_heap: list[tuple[float, int, int]] = []
        best_cost: dict[tuple[int, int, int], float] = {}
        counter = 0

        def key(pose: PlannerPose) -> tuple[int, int, int]:
            heading_bin = round(
                pose.heading / config.heading_resolution_rad
            )
            return (
                round(pose.x / config.xy_resolution_m),
                round(pose.y / config.xy_resolution_m),
                heading_bin,
            )

        start_key = key(start)
        best_cost[start_key] = 0.0
        heapq.heappush(
            open_heap,
            (0.0, counter, 0),
        )
        steering_choices = (0.0, 0.5, 1.0, -0.5, -1.0)
        directions = (1.0, -1.0)

        goal_index = None
        for _ in range(config.max_expansions):
            if not open_heap:
                break
            _, _, node_index = heapq.heappop(open_heap)
            node = nodes[node_index]
            pose: PlannerPose = node["pose"]
            if self._is_goal(pose, goal_pose):
                goal_index = node_index
                break
            for direction in directions:
                for steering_norm in steering_choices:
                    next_pose = self._advance(
                        pose,
                        steering_norm,
                        direction,
                    )
                    if not (
                        min_x <= next_pose.x <= max_x
                        and min_y <= next_pose.y <= max_y
                    ):
                        continue
                    if (
                        route
                        and self._distance_to_route(next_pose, route)
                        > config.route_corridor_m
                    ):
                        continue
                    if self._path_has_collision(
                        pose,
                        next_pose,
                        steering_norm,
                        direction,
                        obstacle_rectangles,
                    ):
                        continue
                    step_cost = config.step_m
                    if direction < 0.0:
                        step_cost *= config.reverse_penalty
                    step_cost += 0.25 * abs(steering_norm)
                    previous_direction = node["direction"]
                    if (
                        previous_direction
                        and previous_direction != direction
                    ):
                        step_cost += config.direction_change_penalty
                    candidate_cost = node["cost"] + step_cost
                    candidate_key = key(next_pose)
                    if (
                        candidate_key in best_cost
                        and best_cost[candidate_key] <= candidate_cost
                    ):
                        continue
                    best_cost[candidate_key] = candidate_cost
                    nodes.append(
                        {
                            "pose": next_pose,
                            "parent": node_index,
                            "cost": candidate_cost,
                            "gear": "D" if direction > 0.0 else "R",
                            "steering": steering_norm,
                            "direction": direction,
                        }
                    )
                    child_index = len(nodes) - 1
                    heuristic = self._heuristic(next_pose, goal_pose)
                    counter += 1
                    heapq.heappush(
                        open_heap,
                        (
                            candidate_cost + heuristic,
                            counter,
                            child_index,
                        ),
                    )

        if goal_index is None:
            return None
        raw_points = self._reconstruct(nodes, goal_index)
        if not raw_points:
            return None
        points = list(self._densify_points(raw_points))
        forward_distance = 0.0
        reverse_distance = 0.0
        gear_changes = 0
        previous_gear = points[0].gear
        for previous, current in zip(points, points[1:]):
            segment_distance = hypot(
                current.pose.x - previous.pose.x,
                current.pose.y - previous.pose.y,
            )
            if current.gear == "R":
                reverse_distance += segment_distance
            else:
                forward_distance += segment_distance
            if current.gear != previous_gear:
                gear_changes += 1
            previous_gear = current.gear
        return ParkingPlan(
            points=tuple(points),
            reversed_distance_m=reverse_distance,
            forward_distance_m=forward_distance,
            gear_changes=gear_changes,
        )

    def _densify_points(
        self,
        points: tuple[ParkingPathPoint, ...],
    ) -> tuple[ParkingPathPoint, ...]:
        if len(points) < 2:
            return points
        dense = [points[0]]
        for previous, current in zip(points, points[1:]):
            segment_length = hypot(
                current.pose.x - previous.pose.x,
                current.pose.y - previous.pose.y,
            )
            if segment_length <= 1e-9:
                continue
            samples = max(
                1,
                int(
                    ceil(
                        segment_length
                        / max(self.config.arc_sample_m, 1e-6)
                    )
                ),
            )
            sample_length = segment_length / samples
            direction = 1.0 if current.gear == "D" else -1.0
            pose = previous.pose
            for sample in range(1, samples + 1):
                pose = self._advance_arc_fraction(
                    pose,
                    current.steering,
                    direction,
                    sample_length,
                )
                fraction = sample / samples
                dense.append(
                    ParkingPathPoint(
                        pose=pose,
                        gear=current.gear,
                        steering=current.steering,
                        cost=(
                            previous.cost
                            + (current.cost - previous.cost) * fraction
                        ),
                    )
                )
        return tuple(dense)

    def _advance(
        self,
        pose: PlannerPose,
        steering_norm: float,
        direction: float,
    ) -> PlannerPose:
        config = self.config
        travel = direction * config.step_m
        steering = steering_norm * config.max_steering_rad
        delta_heading = (
            travel * tan(steering) / config.wheelbase_m
        )
        new_heading = pose.heading + delta_heading
        if abs(steering) <= 1e-9:
            return PlannerPose(
                pose.x + travel * cos(pose.heading),
                pose.y + travel * sin(pose.heading),
                new_heading,
            )
        radius = config.wheelbase_m / tan(steering)
        return PlannerPose(
            pose.x + radius * (sin(new_heading) - sin(pose.heading)),
            pose.y - radius * (cos(new_heading) - cos(pose.heading)),
            new_heading,
        )

    def _path_has_collision(
        self,
        start: PlannerPose,
        end: PlannerPose,
        steering_norm: float,
        direction: float,
        obstacle_rectangles: tuple[tuple[Vec2, ...], ...],
    ) -> bool:
        if not obstacle_rectangles:
            return False
        samples = max(
            2,
            int(
                self.config.step_m
                / max(self.config.arc_sample_m, 1e-6)
                + 0.999999
            ),
        )
        pose = start
        for _ in range(samples):
            pose = self._advance_arc_fraction(
                pose,
                steering_norm,
                direction,
                self.config.step_m / samples,
            )
            ego_rectangle = self._rectangle_corners(
                Vec2(pose.x, pose.y),
                pose.heading,
                self.config.vehicle_length_m
                + 2.0 * self.config.obstacle_margin_m,
                self.config.vehicle_width_m
                + 2.0 * self.config.obstacle_margin_m,
            )
            if any(
                self._rectangles_overlap(ego_rectangle, obstacle)
                for obstacle in obstacle_rectangles
            ):
                return True
        return False

    def _advance_arc_fraction(
        self,
        pose: PlannerPose,
        steering_norm: float,
        direction: float,
        travel: float,
    ) -> PlannerPose:
        steering = steering_norm * self.config.max_steering_rad
        signed_travel = direction * travel
        delta_heading = (
            signed_travel
            * tan(steering)
            / self.config.wheelbase_m
        )
        new_heading = pose.heading + delta_heading
        if abs(steering) <= 1e-9:
            return PlannerPose(
                pose.x + signed_travel * cos(pose.heading),
                pose.y + signed_travel * sin(pose.heading),
                new_heading,
            )
        radius = self.config.wheelbase_m / tan(steering)
        return PlannerPose(
            pose.x + radius * (sin(new_heading) - sin(pose.heading)),
            pose.y - radius * (cos(new_heading) - cos(pose.heading)),
            new_heading,
        )

    def _obstacle_rectangles(
        self,
        observation: Observation,
    ) -> tuple[tuple[Vec2, ...], ...]:
        rectangles = []
        for obstacle in observation.obstacles:
            if (
                obstacle.kind.upper() in _NON_PHYSICAL_OBSTACLE_KINDS
                or obstacle.length_m <= 0.0
                or obstacle.width_m <= 0.0
            ):
                continue
            rectangles.append(
                self._rectangle_corners(
                    obstacle.position,
                    obstacle.heading_rad,
                    obstacle.length_m,
                    obstacle.width_m,
                )
            )
        return tuple(rectangles)

    @staticmethod
    def _rectangle_corners(
        center: Vec2,
        heading: float,
        length: float,
        width: float,
    ) -> tuple[Vec2, ...]:
        forward = Vec2(cos(heading), sin(heading))
        left = Vec2(-forward.y, forward.x)
        return tuple(
            Vec2(
                center.x
                + forward.x * longitudinal
                + left.x * lateral,
                center.y
                + forward.y * longitudinal
                + left.y * lateral,
            )
            for longitudinal, lateral in (
                (length / 2.0, width / 2.0),
                (length / 2.0, -width / 2.0),
                (-length / 2.0, -width / 2.0),
                (-length / 2.0, width / 2.0),
            )
        )

    @staticmethod
    def _rectangles_overlap(
        first: tuple[Vec2, ...],
        second: tuple[Vec2, ...],
    ) -> bool:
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

    def _is_goal(
        self,
        pose: PlannerPose,
        goal: PlannerPose,
    ) -> bool:
        return (
            hypot(pose.x - goal.x, pose.y - goal.y)
            <= self.config.goal_xy_tolerance_m
            and abs(_normalize_angle(pose.heading - goal.heading))
            <= self.config.goal_heading_tolerance_rad
        )

    def _heuristic(
        self,
        pose: PlannerPose,
        goal: PlannerPose,
    ) -> float:
        return (
            hypot(pose.x - goal.x, pose.y - goal.y)
            + self.config.heading_heuristic_weight
            * abs(_normalize_angle(goal.heading - pose.heading))
        )

    def _distance_to_route(
        self,
        pose: PlannerPose,
        route: tuple[Vec2, ...],
    ) -> float:
        if len(route) < 2:
            return 0.0
        point = Vec2(pose.x, pose.y)
        best = float("inf")
        for start, end in zip(route, route[1:]):
            dx = end.x - start.x
            dy = end.y - start.y
            length_sq = dx * dx + dy * dy
            if length_sq <= 1e-9:
                projected = start
            else:
                fraction = _clamp(
                    (
                        (point.x - start.x) * dx
                        + (point.y - start.y) * dy
                    )
                    / length_sq,
                    0.0,
                    1.0,
                )
                projected = Vec2(
                    start.x + fraction * dx,
                    start.y + fraction * dy,
                )
            best = min(best, point.distance_to(projected))
        return best

    def _reconstruct(
        self,
        nodes: list[dict],
        goal_index: int,
    ) -> tuple[ParkingPathPoint, ...]:
        points = []
        index = goal_index
        while index >= 0:
            node = nodes[index]
            pose = node["pose"]
            points.append(
                ParkingPathPoint(
                    pose=PlannerPose(pose.x, pose.y, pose.heading),
                    gear=node["gear"],
                    steering=node["steering"],
                    cost=node["cost"],
                )
            )
            index = node["parent"]
        points.reverse()
        return tuple(points)


@dataclass(frozen=True)
class ParkingFollowerConfig:
    wheelbase_m: float = 2.7
    max_steering_rad: float = 0.6
    forward_speed_mps: float = 0.55
    reverse_speed_mps: float = 0.40
    throttle_gain: float = 0.03
    brake_gain: float = 0.15
    max_throttle: float = 0.012
    max_brake: float = 0.20
    goal_xy_tolerance_m: float = 0.20
    goal_heading_tolerance_rad: float = 0.20
    gear_change_speed_mps: float = 0.08
    path_lookahead_m: float = 0.5
    progress_search_ahead: int = 35
    launch_distance_m: float = 0.20
    max_path_error_m: float = 1.20


class ParkingPathFollower:
    def __init__(
        self,
        plan: ParkingPlan,
        config: ParkingFollowerConfig | None = None,
    ) -> None:
        self.plan = plan
        self.config = config or ParkingFollowerConfig()
        self._index = 0
        self._started = False
        self._launching = True
        self._stopping_for_goal = False
        self._last_position: Vec2 | None = None
        self._segment_progress_m = 0.0
        self._launch_start_position: Vec2 | None = None

    @property
    def complete(self) -> bool:
        return self._index >= len(self.plan.points) - 1

    def step(self, observation: Observation) -> ControlCommand:
        if not self.plan.points:
            return ControlCommand(brake=1.0, gear="D")
        speed = max(0.0, observation.ego.speed_mps)
        if not self._started:
            if speed > self.config.gear_change_speed_mps:
                return ControlCommand(
                    brake=1.0,
                    gear=self.plan.points[0].gear,
                )
            self._started = True
        current_position = Vec2(
            observation.ego.pose.x,
            observation.ego.pose.y,
        )
        if self._last_position is not None:
            self._segment_progress_m += current_position.distance_to(
                self._last_position
            )
        self._last_position = current_position
        current_pose = PlannerPose(
            observation.ego.pose.x,
            observation.ego.pose.y,
            observation.ego.pose.heading_rad,
        )
        search_end = min(
            len(self.plan.points),
            self._index + self.config.progress_search_ahead + 1,
        )
        nearest_index = min(
            range(self._index, search_end),
            key=lambda index: hypot(
                self.plan.points[index].pose.x - current_pose.x,
                self.plan.points[index].pose.y - current_pose.y,
            ),
        )
        nearest_path_error = hypot(
            self.plan.points[nearest_index].pose.x - current_pose.x,
            self.plan.points[nearest_index].pose.y - current_pose.y,
        )
        self._index = max(self._index, nearest_index)
        if (
            nearest_path_error > self.config.max_path_error_m
            and current_position.distance_to(
                Vec2(
                    self.plan.points[0].pose.x,
                    self.plan.points[0].pose.y,
                )
            )
            > self.config.launch_distance_m
        ):
            return ControlCommand(
                brake=1.0,
                gear=self._current_gear(),
            )

        goal = self.plan.points[-1].pose
        if self._stopping_for_goal:
            if speed <= self.config.gear_change_speed_mps:
                return ControlCommand(brake=1.0, gear="P")
            return ControlCommand(
                brake=1.0,
                gear=self._current_gear(),
            )
        if (
            hypot(goal.x - current_pose.x, goal.y - current_pose.y)
            <= self.config.goal_xy_tolerance_m
            and abs(_normalize_angle(goal.heading - current_pose.heading))
            <= self.config.goal_heading_tolerance_rad
        ):
            self._stopping_for_goal = True
            return ControlCommand(
                brake=1.0,
                gear=self._current_gear(),
            )

        current_gear = self.plan.points[self._index].gear
        gear_end_index = len(self.plan.points) - 1
        for index in range(self._index + 1, len(self.plan.points)):
            if self.plan.points[index].gear != current_gear:
                gear_end_index = index - 1
                break
        if (
            self._index >= gear_end_index
            and gear_end_index < len(self.plan.points) - 1
        ):
            if speed > self.config.gear_change_speed_mps:
                return ControlCommand(brake=1.0, gear=current_gear)
            self._index = gear_end_index + 1
            current_gear = self.plan.points[self._index].gear
            self._launching = True
            self._launch_start_position = current_position
            gear_end_index = len(self.plan.points) - 1
            for index in range(self._index + 1, len(self.plan.points)):
                if self.plan.points[index].gear != current_gear:
                    gear_end_index = index - 1
                    break
        segment_index = self._lookahead_index(
            self._index,
            gear_end_index,
        )
        gear = self.plan.points[segment_index].gear
        if gear != current_gear:
            if speed > self.config.gear_change_speed_mps:
                return ControlCommand(brake=1.0, gear=current_gear)
            self._index = min(
                segment_index,
                len(self.plan.points) - 1,
            )
            current_gear = gear
            self._launching = True
            self._launch_start_position = current_position
            segment_index = self._lookahead_index(
                self._index,
                len(self.plan.points) - 1,
            )
        if current_gear != self.plan.points[segment_index].gear:
            if speed > self.config.gear_change_speed_mps:
                return ControlCommand(brake=1.0, gear=current_gear)
            self._index = segment_index
            current_gear = self.plan.points[segment_index].gear
            self._launching = True
            self._launch_start_position = current_position
        if self._launching:
            if self._launch_start_position is None:
                self._launch_start_position = current_position
            launch_distance = current_position.distance_to(
                self._launch_start_position
            )
            if (
                speed <= self.config.gear_change_speed_mps
                and launch_distance < self.config.launch_distance_m
            ):
                return ControlCommand(
                    throttle=self.config.max_throttle,
                    gear=current_gear,
                )
            self._launching = False
            self._launch_start_position = None
        target = self.plan.points[segment_index]
        dx = target.pose.x - current_pose.x
        dy = target.pose.y - current_pose.y
        cos_heading = cos(current_pose.heading)
        sin_heading = sin(current_pose.heading)
        local_x = cos_heading * dx + sin_heading * dy
        local_y = -sin_heading * dx + cos_heading * dy
        if gear == "R":
            local_x = -local_x
            local_y = -local_y
        distance_sq = max(local_x * local_x + local_y * local_y, 1e-6)
        steering_angle = atan(
            2.0 * self.config.wheelbase_m * local_y / distance_sq
        )
        if gear == "R":
            steering_angle = -steering_angle
        steering = _clamp(
            steering_angle / self.config.max_steering_rad,
            -1.0,
            1.0,
        )
        desired_speed = (
            self.config.forward_speed_mps
            if gear == "D"
            else self.config.reverse_speed_mps
        )
        if gear_end_index > self._index:
            cusp = self.plan.points[gear_end_index].pose
            cusp_distance = hypot(
                cusp.x - current_pose.x,
                cusp.y - current_pose.y,
            )
            desired_speed = min(
                desired_speed,
                (2.0 * 0.35 * max(0.0, cusp_distance - 0.08)) ** 0.5,
            )
        speed_error = desired_speed - speed
        if speed_error >= 0.0:
            throttle = _clamp(
                speed_error * self.config.throttle_gain,
                0.0,
                self.config.max_throttle,
            )
            brake = 0.0
        else:
            throttle = 0.0
            brake = _clamp(
                -speed_error * self.config.brake_gain,
                0.0,
                self.config.max_brake,
            )
        return ControlCommand(
            throttle=throttle,
            brake=brake,
            steering=steering,
            gear=gear,
        )

    def _current_gear(self) -> str:
        return self.plan.points[self._index].gear

    def _lookahead_index(
        self,
        start_index: int,
        end_index: int,
    ) -> int:
        index = start_index
        traveled = 0.0
        while index < end_index:
            current = self.plan.points[index].pose
            following = self.plan.points[index + 1].pose
            traveled += hypot(
                following.x - current.x,
                following.y - current.y,
            )
            index += 1
            if traveled >= self.config.path_lookahead_m:
                break
        return index
