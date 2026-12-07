from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, cos, hypot, sin, sqrt

from aic_drive.control.geometry import (
    bearing_to_target,
    normalize_angle,
    point_at_lookahead,
    project_point_to_polyline,
)
from aic_drive.control.parking_planner import (
    HybridAStarConfig,
    ParkingPathFollower,
    ParkingPlanner,
    PlannerPose,
)
from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.domain import (
    ControlCommand,
    Observation,
    ObstacleObservation,
    TrafficLightObservation,
    Vec2,
)

SUPPORTED_SCENES = (
    "有行人右转",
    "垂直车道泊车",
    "平行车道泊车",
    "异形车道泊车",
    "斜坡泊车",
    "绿灯禁行",
    "车辆汇入",
    "车辆切出",
)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class Post19Config:
    parking_route_speed_mps: float = 2.0
    parking_plan_trigger_m: float = 7.5
    parking_plan_retry_distance_m: float = 1.2
    parking_stopped_speed_mps: float = 0.08
    parking_stage_tolerance_m: float = 0.25
    parking_stall_timeout_s: float = 4.0
    pedestrian_conflict_m: float = 18.0
    pedestrian_route_radius_m: float = 3.5
    pedestrian_yield_m: float = 6.0
    traffic_light_slowdown_m: float = 30.0
    traffic_light_stop_m: float = 2.5
    traffic_light_decel_mps2: float = 1.2
    junction_speed_mps: float = 3.0
    merge_speed_mps: float = 4.0
    turn_signal_lookahead_m: float = 12.0
    turn_signal_threshold_rad: float = 0.3


class Post19SceneController:
    def __init__(
        self,
        config: Post19Config | None = None,
        planner: ParkingPlanner | None = None,
    ) -> None:
        self.config = config or Post19Config()
        self.planner = planner or ParkingPlanner(
            HybridAStarConfig(max_expansions=4000)
        )
        self.fallback_planner = ParkingPlanner(
            HybridAStarConfig(max_expansions=14000)
        )
        self._parking_follower: ParkingPathFollower | None = None
        self._parking_stage: PlannerPose | None = None
        self._parking_stage_reached = False
        self._last_parking_plan_position: Vec2 | None = None
        self._parking_progress_position: Vec2 | None = None
        self._parking_progress_time_s = 0.0

    @staticmethod
    def supports(scene_name: str) -> bool:
        return any(name in scene_name for name in SUPPORTED_SCENES)

    def reset(self, observation: Observation) -> None:
        self._parking_follower = None
        self._parking_stage = None
        self._parking_stage_reached = False
        self._last_parking_plan_position = None
        self._parking_progress_position = None
        self._parking_progress_time_s = 0.0

    def step(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        scene_name = str(observation.metadata.get("scene_name", ""))
        if "有行人右转" in scene_name:
            return self._pedestrian_right_turn(observation, follower)
        if "泊车" in scene_name:
            return self._parking(observation, follower)
        if "绿灯禁行" in scene_name:
            return self._blocked_green(observation, follower)
        if "车辆汇入" in scene_name or "车辆切出" in scene_name:
            return self._merge_or_exit(observation, follower)
        return follower.step(observation)

    def _pedestrian_right_turn(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        control_observation = self._extend_to_target(observation)
        target_speed = self.config.junction_speed_mps
        hold = False
        light = self._nearest_traffic_light(control_observation)
        if light is not None:
            light_observation, distance_m = light
            state = light_observation.right_state.upper()
            if state in {"RED", "YELLOW"}:
                target_speed = min(
                    target_speed,
                    self._approach_speed(
                        distance_m,
                        self.config.traffic_light_stop_m,
                        self.config.traffic_light_decel_mps2,
                    ),
                )
                hold = distance_m <= self.config.traffic_light_stop_m + 0.4
        pedestrian_clearance = self._pedestrian_clearance(
            control_observation
        )
        if pedestrian_clearance is not None:
            target_speed = min(
                target_speed,
                self._approach_speed(
                    pedestrian_clearance,
                    self.config.pedestrian_yield_m,
                    1.8,
                ),
            )
            hold = hold or (
                pedestrian_clearance <= self.config.pedestrian_yield_m + 0.4
            )
        command = follower.step(
            control_observation,
            target_speed_mps=target_speed,
            stop_at_route_end=True,
            cross_track_gain_per_m=2.0,
            max_brake=0.4,
            max_lateral_acceleration_mps2=4.0,
            curve_max_throttle=0.08,
            curve_lookahead_m=4.5,
        )
        if hold:
            command = replace(
                command,
                throttle=0.0,
                brake=max(command.brake, 0.08),
            )
        return replace(command, right_blinker_on=True)

    def _parking(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        if observation.target_point is None:
            return follower.step(observation)
        if self._parking_follower is not None:
            command = self._parking_follower.step(observation)
            position = observation.ego.pose.position
            if (
                self._parking_progress_position is None
                or position.distance_to(self._parking_progress_position)
                >= 0.05
                or observation.ego.speed_mps > 0.08
            ):
                self._parking_progress_position = position
                self._parking_progress_time_s = observation.timestamp_s
            elif (
                command.gear in {"D", "R"}
                and command.throttle > 0.0
                and observation.timestamp_s
                - self._parking_progress_time_s
                >= self.config.parking_stall_timeout_s
            ):
                self._parking_follower = None
                self._last_parking_plan_position = None
                return ControlCommand(brake=1.0, gear="D")
            return command
        scene_name = str(observation.metadata.get("scene_name", ""))
        is_parallel = "平行车道泊车" in scene_name or "斜坡泊车" in scene_name
        is_perpendicular = (
            not is_parallel
            and self._is_perpendicular_parking(observation)
        )
        needs_stage = is_parallel or is_perpendicular
        if needs_stage and not self._parking_stage_reached:
            if self._parking_stage is None:
                self._parking_stage = self._parking_stage_pose(
                    observation,
                    is_parallel=is_parallel,
                )
            if self._parking_stage is None:
                return ControlCommand(brake=1.0, gear="D")
            stage_distance = observation.ego.pose.position.distance_to(
                Vec2(
                    self._parking_stage.x,
                    self._parking_stage.y,
                )
            )
            if (
                stage_distance <= self.config.parking_stage_tolerance_m
                and observation.ego.speed_mps <= 0.08
            ):
                self._parking_stage_reached = True
            else:
                stage_route = (
                    observation.ego.pose.position,
                    Vec2(
                        self._parking_stage.x,
                        self._parking_stage.y,
                    ),
                )
                if stage_distance <= 0.8 and observation.ego.speed_mps > 0.08:
                    return ControlCommand(
                        brake=self._parking_stop_brake(
                            observation.ego.speed_mps
                        ),
                        gear="D",
                    )
                return follower.step(
                    replace(observation, route=stage_route),
                    target_speed_mps=0.8,
                    stop_at_route_end=True,
                    max_brake=0.25,
                    throttle_speed_gain_per_mps=0.05,
                    max_throttle=0.012,
                    curve_max_throttle=0.008,
                    curve_lookahead_m=3.0,
                )
        target_distance = observation.ego.pose.position.distance_to(
            observation.target_point
        )
        if target_distance <= self.config.parking_plan_trigger_m:
            retry_due = (
                self._last_parking_plan_position is None
                or observation.ego.pose.position.distance_to(
                    self._last_parking_plan_position
                )
                >= self.config.parking_plan_retry_distance_m
            )
            if retry_due:
                if observation.ego.speed_mps > self.config.parking_stopped_speed_mps:
                    return ControlCommand(
                        brake=self._parking_stop_brake(
                            observation.ego.speed_mps
                        ),
                        gear="D",
                    )
                self._last_parking_plan_position = (
                    observation.ego.pose.position
                )
                goal_poses = self._parking_goal_poses(observation)
                attempts = (
                    (self.planner, goal_poses[:1]),
                    (self.fallback_planner, tuple(reversed(goal_poses))),
                )
                for planner, ordered_goals in attempts:
                    for goal_pose in ordered_goals:
                        plan = planner.plan(observation, goal_pose)
                        if plan is None:
                            continue
                        if plan.reversed_distance_m < 0.5:
                            continue
                        self._parking_follower = ParkingPathFollower(plan)
                        return self._parking_follower.step(observation)
        control_observation = self._extend_to_target(observation)
        return follower.step(
            control_observation,
            target_speed_mps=min(
                self.config.parking_route_speed_mps,
                2.0,
            ),
            stop_at_route_end=False,
            max_brake=0.3,
            throttle_speed_gain_per_mps=0.05,
            max_throttle=0.012,
            curve_max_throttle=0.008,
            curve_lookahead_m=4.0,
        )

    def _parking_stage_pose(
        self,
        observation: Observation,
        *,
        is_parallel: bool,
    ) -> PlannerPose | None:
        target = observation.target_point
        if target is None:
            return None
        slot = self._parking_slot(observation)
        if slot is None:
            return None
        axis = Vec2(
            cos(slot.heading_rad),
            sin(slot.heading_rad),
        )
        if not is_parallel:
            to_ego = Vec2(
                observation.ego.pose.x - target.x,
                observation.ego.pose.y - target.y,
            )
            if axis.x * to_ego.x + axis.y * to_ego.y < 0.0:
                axis = Vec2(-axis.x, -axis.y)
            stage_distance = (
                slot.length_m / 2.0
                + observation.ego.length_m / 2.0
                + 0.5
            )
            pull_forward = observation.ego.length_m * 0.8
            ego_forward = Vec2(
                cos(observation.ego.pose.heading_rad),
                sin(observation.ego.pose.heading_rad),
            )
            return PlannerPose(
                target.x
                + axis.x * stage_distance
                + ego_forward.x * pull_forward,
                target.y
                + axis.y * stage_distance
                + ego_forward.y * pull_forward,
                observation.ego.pose.heading_rad,
            )
        ego_forward = Vec2(
            cos(observation.ego.pose.heading_rad),
            sin(observation.ego.pose.heading_rad),
        )
        if axis.x * ego_forward.x + axis.y * ego_forward.y < 0.0:
            axis = Vec2(-axis.x, -axis.y)
        to_ego = Vec2(
            observation.ego.pose.x - target.x,
            observation.ego.pose.y - target.y,
        )
        stage_longitudinal = (
            slot.length_m / 2.0
            + observation.ego.length_m / 2.0
            + 0.6
        )
        road_normal = Vec2(-axis.y, axis.x)
        lateral_component = (
            road_normal.x * to_ego.x
            + road_normal.y * to_ego.y
        )
        lateral_sign = 1.0 if lateral_component >= 0.0 else -1.0
        stage_lateral = max(3.6, abs(lateral_component) + 0.2)
        return PlannerPose(
            x=target.x
            + axis.x * stage_longitudinal
            + road_normal.x * lateral_sign * stage_lateral,
            y=target.y
            + axis.y * stage_longitudinal
            + road_normal.y * lateral_sign * stage_lateral,
            heading=atan2(axis.y, axis.x),
        )

    def _is_perpendicular_parking(
        self,
        observation: Observation,
    ) -> bool:
        slot = self._parking_slot(observation)
        if slot is None:
            return False
        angle = abs(
            normalize_angle(
                observation.ego.pose.heading_rad - slot.heading_rad
            )
        )
        axis_angle = min(angle, 3.141592653589793 - angle)
        return axis_angle >= 1.35

    @staticmethod
    def _parking_slot(
        observation: Observation,
    ) -> ObstacleObservation | None:
        target = observation.target_point
        if target is None:
            return None
        candidates = [
            obstacle
            for obstacle in observation.obstacles
            if obstacle.kind.upper() == "PARKING_SLOT"
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda obstacle: obstacle.position.distance_to(target),
        )

    @staticmethod
    def _parking_stop_brake(speed_mps: float) -> float:
        return _clamp(0.12 * max(0.0, speed_mps), 0.05, 0.30)

    def _blocked_green(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        control_observation = self._extend_to_target(observation)
        target_speed = self.config.junction_speed_mps
        hold = False
        light = self._nearest_traffic_light(control_observation)
        if light is not None:
            light_observation, distance_m = light
            state = light_observation.straight_state.upper()
            if state in {"RED", "YELLOW"}:
                target_speed = min(
                    target_speed,
                    self._approach_speed(
                        distance_m,
                        self.config.traffic_light_stop_m,
                        self.config.traffic_light_decel_mps2,
                    ),
                )
                hold = distance_m <= self.config.traffic_light_stop_m + 0.4
            elif self._intersection_blocked(control_observation):
                target_speed = min(
                    target_speed,
                    self._approach_speed(
                        distance_m,
                        self.config.traffic_light_stop_m,
                        self.config.traffic_light_decel_mps2,
                    ),
                )
                hold = distance_m <= self.config.traffic_light_stop_m + 0.4
        command = follower.step(
            control_observation,
            target_speed_mps=target_speed,
            stop_at_route_end=True,
            cross_track_gain_per_m=2.0,
            max_brake=0.4,
            max_lateral_acceleration_mps2=4.0,
            curve_max_throttle=0.08,
            curve_lookahead_m=4.5,
        )
        if hold:
            command = replace(
                command,
                throttle=0.0,
                brake=max(command.brake, 0.08),
            )
        return command

    def _merge_or_exit(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        control_observation = self._extend_to_target(observation)
        left, right = self._route_turn_signals(
            control_observation,
            follower,
        )
        command = follower.step(
            control_observation,
            target_speed_mps=self.config.merge_speed_mps,
            stop_at_route_end=True,
            cross_track_gain_per_m=2.0,
            max_brake=0.15,
            curvature_lookahead_m=10.0,
            max_lateral_acceleration_mps2=3.0,
            curve_max_throttle=0.08,
            curve_lookahead_m=4.0,
        )
        return replace(
            command,
            left_blinker_on=left,
            right_blinker_on=right,
        )

    @staticmethod
    def _extend_to_target(observation: Observation) -> Observation:
        target = observation.target_point
        if target is None:
            return observation
        route = observation.route
        if not route:
            return replace(
                observation,
                route=(observation.ego.pose.position, target),
            )
        if route[-1].distance_to(target) <= 1e-6:
            return observation
        return replace(observation, route=(*route, target))

    def _parking_goal_pose(
        self,
        observation: Observation,
    ) -> PlannerPose | None:
        goals = self._parking_goal_poses(observation)
        return goals[0] if goals else None

    def _parking_goal_poses(
        self,
        observation: Observation,
    ) -> tuple[PlannerPose, ...]:
        target = observation.target_point
        if target is None:
            return ()
        slots = [
            obstacle
            for obstacle in observation.obstacles
            if obstacle.kind.upper() == "PARKING_SLOT"
        ]
        if not slots:
            return ()
        slot = min(
            slots,
            key=lambda obstacle: obstacle.position.distance_to(target),
        )
        return (
            PlannerPose(
                target.x,
                target.y,
                slot.heading_rad,
            ),
        )

    def _pedestrian_clearance(
        self,
        observation: Observation,
    ) -> float | None:
        if not observation.route:
            return None
        clearances = []
        pose = observation.ego.pose
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        for obstacle in observation.obstacles:
            if obstacle.kind.upper() != "PEDESTRIAN":
                continue
            dx = obstacle.position.x - pose.x
            dy = obstacle.position.y - pose.y
            longitudinal = cos_heading * dx + sin_heading * dy
            if (
                longitudinal < -1.0
                or longitudinal > self.config.pedestrian_conflict_m
            ):
                continue
            projection = project_point_to_polyline(
                obstacle.position,
                observation.route,
            )
            if (
                projection is None
                or projection.distance_m
                > self.config.pedestrian_route_radius_m
            ):
                continue
            clearances.append(max(0.0, hypot(dx, dy) - 2.0))
        return min(clearances) if clearances else None

    def _intersection_blocked(self, observation: Observation) -> bool:
        pose = observation.ego.pose
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        for obstacle in observation.obstacles:
            if obstacle.kind.upper() in {
                "PARKING_SLOT",
                "PEDESTRIAN",
                "ROAD_MARK",
                "TRAFFIC_LIGHT",
                "TRAFFIC_SIGN",
            }:
                continue
            dx = obstacle.position.x - pose.x
            dy = obstacle.position.y - pose.y
            longitudinal = cos_heading * dx + sin_heading * dy
            lateral = -sin_heading * dx + cos_heading * dy
            if (
                0.0 <= longitudinal <= 18.0
                and abs(lateral) <= 4.0
                and obstacle.speed_mps <= 0.8
            ):
                return True
        return False

    @staticmethod
    def _nearest_traffic_light(
        observation: Observation,
    ) -> tuple[TrafficLightObservation, float] | None:
        pose = observation.ego.pose
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        candidates = []
        for light in observation.traffic_lights:
            dx = light.position.x - pose.x
            dy = light.position.y - pose.y
            longitudinal = cos_heading * dx + sin_heading * dy
            lateral = -sin_heading * dx + cos_heading * dy
            if longitudinal < -2.0 or abs(lateral) > 12.0:
                continue
            candidates.append((light, hypot(dx, dy)))
        return min(candidates, key=lambda item: item[1]) if candidates else None

    def _route_turn_signals(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> tuple[bool, bool]:
        if not observation.route:
            return False, False
        projection = project_point_to_polyline(
            observation.ego.pose.position,
            observation.route,
            start_index=max(0, follower._route_progress_index - 3),
            end_index=min(
                len(observation.route) - 1,
                follower._route_progress_index + 40,
            ),
        )
        target = point_at_lookahead(
            observation.route,
            observation.ego.pose.position,
            self.config.turn_signal_lookahead_m,
            projection=projection,
        )
        if target is None:
            return False, False
        error = normalize_angle(
            bearing_to_target(observation.ego.pose, target)
        )
        if error > self.config.turn_signal_threshold_rad:
            return True, False
        if error < -self.config.turn_signal_threshold_rad:
            return False, True
        return False, False

    @staticmethod
    def _approach_speed(
        distance_m: float,
        stop_margin_m: float,
        decel_mps2: float,
    ) -> float:
        return sqrt(
            2.0
            * decel_mps2
            * max(0.0, distance_m - stop_margin_m)
        )
