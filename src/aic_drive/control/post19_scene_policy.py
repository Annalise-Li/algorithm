from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, hypot, sin, sqrt

from aic_drive.control.geometry import (
    bearing_to_target,
    normalize_angle,
    point_at_lookahead,
    project_point_to_polyline,
    world_to_local,
)
from aic_drive.control.pure_pursuit import PurePursuitController
from aic_drive.domain import (
    ControlCommand,
    Observation,
    TrafficLightObservation,
    Vec2,
)

SUPPORTED_POST19_SCENES = (
    "有行人右转",
    "绿灯禁行",
    "车辆汇入",
    "车辆切出",
)

_NON_BLOCKING_OBSTACLE_KINDS = {
    "BICYCLE",
    "BICYCLE_STATIC",
    "PARKING_SLOT",
    "PEDESTRIAN",
    "ROAD_MARK",
    "RIDER",
    "SPEED_LIMIT_SIGN",
    "TRAFFIC_LIGHT",
    "TRAFFIC_SIGN",
}


@dataclass(frozen=True)
class Post19SceneConfig:
    pedestrian_right_turn_speed_mps: float = 3.5
    pedestrian_conflict_lookahead_m: float = 18.0
    pedestrian_route_radius_m: float = 3.5
    pedestrian_yield_distance_m: float = 7.0
    pedestrian_decel_mps2: float = 1.8
    green_light_speed_mps: float = 4.5
    blocked_intersection_zone_m: float = 16.0
    blocked_obstacle_speed_mps: float = 0.8
    intersection_obstacle_lateral_m: float = 4.5
    traffic_light_stop_margin_m: float = 6.0
    traffic_light_decel_mps2: float = 2.2
    intersection_hold_brake: float = 0.08
    corner_steering_throttle_threshold: float = 0.30
    corner_steering_release_threshold: float = 0.10
    corner_steering_max_throttle: float = 0.025
    merge_speed_mps: float = 4.5
    exit_speed_mps: float = 4.5
    turn_signal_lookahead_m: float = 10.0
    turn_signal_threshold_rad: float = 0.35
    junction_cross_track_gain_per_m: float = 2.0
    junction_curve_lookahead_m: float = 4.5
    junction_curve_max_throttle: float = 0.08
    junction_max_lateral_acceleration_mps2: float = 4.0
    junction_max_brake: float = 0.40
    auxiliary_cross_track_gain_per_m: float = 2.0
    auxiliary_curvature_lookahead_m: float = 10.0
    auxiliary_curve_lookahead_m: float = 4.0
    auxiliary_curve_max_throttle: float = 0.08
    auxiliary_max_lateral_acceleration_mps2: float = 3.0
    auxiliary_max_brake: float = 0.15


class Post19SceneController:
    """Special policies for scenes 20, 25, 26, and 27."""

    def __init__(self, config: Post19SceneConfig | None = None) -> None:
        self.config = config or Post19SceneConfig()
        self._corner_steering_throttle_active = False

    @staticmethod
    def supports(scene_name: str) -> bool:
        normalized = scene_name.casefold()
        return any(name.casefold() in normalized for name in SUPPORTED_POST19_SCENES)

    def reset(self, observation: Observation) -> None:
        self._corner_steering_throttle_active = False

    def step(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        scene_name = str(observation.metadata.get("scene_name", "")).casefold()
        if "有行人右转" in scene_name:
            return self._pedestrian_right_turn(observation, follower)
        if "绿灯禁行" in scene_name:
            return self._blocked_green_light(observation, follower)
        if "车辆汇入" in scene_name:
            return self._merge_or_exit(
                observation,
                follower,
                speed_mps=self.config.merge_speed_mps,
            )
        if "车辆切出" in scene_name:
            return self._merge_or_exit(
                observation,
                follower,
                speed_mps=self.config.exit_speed_mps,
            )
        return follower.step(observation)

    def _pedestrian_right_turn(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        control_observation = self._route_to_target(observation)
        target_speed = self.config.pedestrian_right_turn_speed_mps
        hold = False
        light_result = self._nearest_traffic_light(observation)
        if light_result is not None:
            light, _ = light_result
            light_state = light.right_state.upper()
            stop_line = self._signal_stop_line(light, observation)
            if stop_line is not None and light_state in {"RED", "YELLOW"}:
                _, stop_distance = stop_line
                target_speed = min(
                    target_speed,
                    self._approach_speed(
                        stop_distance,
                        self.config.traffic_light_stop_margin_m,
                        self.config.traffic_light_decel_mps2,
                    ),
                )
                hold = (
                    stop_distance
                    <= self.config.traffic_light_stop_margin_m + 0.4
                )

        pedestrian_clearance = self._pedestrian_clearance(
            control_observation
        )
        if pedestrian_clearance is not None:
            target_speed = min(
                target_speed,
                self._approach_speed(
                    pedestrian_clearance,
                    self.config.pedestrian_yield_distance_m,
                    self.config.pedestrian_decel_mps2,
                ),
            )
            hold = hold or (
                pedestrian_clearance
                <= self.config.pedestrian_yield_distance_m + 0.5
            )

        command = follower.step(
            control_observation,
            target_speed_mps=target_speed,
            stop_at_route_end=True,
            cross_track_gain_per_m=(
                self.config.junction_cross_track_gain_per_m
            ),
            max_brake=self.config.junction_max_brake,
            max_lateral_acceleration_mps2=(
                self.config.junction_max_lateral_acceleration_mps2
            ),
            curve_max_throttle=self.config.junction_curve_max_throttle,
            curve_lookahead_m=self.config.junction_curve_lookahead_m,
        )
        command = self._apply_corner_throttle_guard(command)
        if hold:
            command = self._hold(command, observation)
        return replace(command, right_blinker_on=True)

    def _blocked_green_light(
        self,
        observation: Observation,
        follower: PurePursuitController,
    ) -> ControlCommand:
        control_observation = self._route_to_target(observation)
        target_speed = self.config.green_light_speed_mps
        hold = False
        light_result = self._nearest_traffic_light(observation)
        light = None if light_result is None else light_result[0]
        light_state = light.straight_state.upper() if light is not None else ""
        stop_line = (
            None
            if light is None
            else self._signal_stop_line(light, observation)
        )

        if stop_line is not None and light_state in {"RED", "YELLOW"}:
            _, stop_distance = stop_line
            target_speed = self._approach_speed(
                stop_distance,
                self.config.traffic_light_stop_margin_m,
                self.config.traffic_light_decel_mps2,
            )
            hold = (
                stop_distance
                <= self.config.traffic_light_stop_margin_m + 0.4
            )
        elif self._intersection_is_blocked(
            observation,
            None if stop_line is None else stop_line[1],
        ):
            if stop_line is not None:
                _, stop_distance = stop_line
                target_speed = self._approach_speed(
                    stop_distance,
                    self.config.traffic_light_stop_margin_m,
                    self.config.traffic_light_decel_mps2,
                )
                hold = (
                    stop_distance
                    <= self.config.traffic_light_stop_margin_m + 0.4
                )
            else:
                target_speed = 0.0
                hold = True

        command = follower.step(
            control_observation,
            target_speed_mps=target_speed,
            stop_at_route_end=True,
            cross_track_gain_per_m=(
                self.config.junction_cross_track_gain_per_m
            ),
            max_brake=self.config.junction_max_brake,
            max_lateral_acceleration_mps2=(
                self.config.junction_max_lateral_acceleration_mps2
            ),
            curve_max_throttle=self.config.junction_curve_max_throttle,
            curve_lookahead_m=self.config.junction_curve_lookahead_m,
        )
        command = self._apply_corner_throttle_guard(command)
        if hold:
            command = self._hold(command, observation)
        return command

    def _merge_or_exit(
        self,
        observation: Observation,
        follower: PurePursuitController,
        *,
        speed_mps: float,
    ) -> ControlCommand:
        control_observation = self._route_to_target(observation)
        left_blinker_on, right_blinker_on = self._route_turn_signals(
            control_observation,
            follower,
        )
        command = follower.step(
            control_observation,
            target_speed_mps=speed_mps,
            stop_at_route_end=True,
            cross_track_gain_per_m=(
                self.config.auxiliary_cross_track_gain_per_m
            ),
            max_brake=self.config.auxiliary_max_brake,
            curvature_lookahead_m=(
                self.config.auxiliary_curvature_lookahead_m
            ),
            max_lateral_acceleration_mps2=(
                self.config.auxiliary_max_lateral_acceleration_mps2
            ),
            curve_max_throttle=self.config.auxiliary_curve_max_throttle,
            curve_lookahead_m=self.config.auxiliary_curve_lookahead_m,
        )
        return replace(
            command,
            left_blinker_on=left_blinker_on,
            right_blinker_on=right_blinker_on,
        )

    @staticmethod
    def _route_to_target(
        observation: Observation,
    ) -> Observation:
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
        return replace(
            observation,
            route=(*route, target),
        )

    def _pedestrian_clearance(
        self,
        observation: Observation,
    ) -> float | None:
        if not observation.route:
            return None
        clearances: list[float] = []
        for obstacle in observation.obstacles:
            if obstacle.kind.upper() != "PEDESTRIAN":
                continue
            local = world_to_local(
                obstacle.position,
                observation.ego.pose,
            )
            if (
                local.x < -1.0
                or local.x > self.config.pedestrian_conflict_lookahead_m
            ):
                continue
            projection = project_point_to_polyline(
                obstacle.position,
                observation.route,
            )
            if (
                projection is None
                or projection.distance_m > self.config.pedestrian_route_radius_m
            ):
                continue
            clearance = max(
                0.0,
                hypot(local.x, local.y) - 2.0,
            )
            clearances.append(clearance)
        return min(clearances) if clearances else None

    def _intersection_is_blocked(
        self,
        observation: Observation,
        line_distance: float | None,
    ) -> bool:
        for obstacle in observation.obstacles:
            if obstacle.kind.upper() in _NON_BLOCKING_OBSTACLE_KINDS:
                continue
            local = world_to_local(
                obstacle.position,
                observation.ego.pose,
            )
            if (
                local.x < 0.0
                or abs(local.y) > self.config.intersection_obstacle_lateral_m
            ):
                continue
            if obstacle.speed_mps > self.config.blocked_obstacle_speed_mps:
                continue
            obstacle_distance = hypot(local.x, local.y)
            if line_distance is not None:
                blocking_limit = (
                    line_distance + self.config.blocked_intersection_zone_m
                )
            else:
                blocking_limit = self.config.blocked_intersection_zone_m
            if obstacle_distance <= blocking_limit:
                return True
        return False

    def _nearest_traffic_light(
        self,
        observation: Observation,
    ) -> tuple[TrafficLightObservation, float] | None:
        pose = observation.ego.pose
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        candidates: list[tuple[TrafficLightObservation, float]] = []
        for light in observation.traffic_lights:
            dx = light.position.x - pose.x
            dy = light.position.y - pose.y
            longitudinal = cos_heading * dx + sin_heading * dy
            lateral = -sin_heading * dx + cos_heading * dy
            if longitudinal < -2.0 or abs(lateral) > 12.0:
                continue
            candidates.append((light, hypot(dx, dy)))
        if not candidates:
            return None
        return min(candidates, key=lambda candidate: candidate[1])

    def _signal_stop_line(
        self,
        light: TrafficLightObservation,
        observation: Observation,
    ) -> tuple[Vec2, float] | None:
        point = light.stop_line or light.position
        local = world_to_local(point, observation.ego.pose)
        if local.x < -0.5 or abs(local.y) > 10.0:
            return None
        return point, hypot(local.x, local.y)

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
                follower._route_progress_index + 30,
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
        heading_error = normalize_angle(
            bearing_to_target(observation.ego.pose, target)
        )
        if heading_error > self.config.turn_signal_threshold_rad:
            return True, False
        if heading_error < -self.config.turn_signal_threshold_rad:
            return False, True
        return False, False

    def _approach_speed(
        self,
        distance_m: float,
        stop_margin_m: float,
        decel_mps2: float,
    ) -> float:
        return sqrt(
            2.0
            * decel_mps2
            * max(0.0, distance_m - stop_margin_m)
        )

    def _apply_corner_throttle_guard(
        self,
        command: ControlCommand,
    ) -> ControlCommand:
        absolute_steering = abs(command.steering)
        if (
            absolute_steering
            >= self.config.corner_steering_throttle_threshold
        ):
            self._corner_steering_throttle_active = True
        elif (
            absolute_steering
            <= self.config.corner_steering_release_threshold
        ):
            self._corner_steering_throttle_active = False
        if self._corner_steering_throttle_active:
            return replace(
                command,
                throttle=min(
                    command.throttle,
                    self.config.corner_steering_max_throttle,
                ),
            )
        return command

    def _hold(
        self,
        command: ControlCommand,
        observation: Observation,
    ) -> ControlCommand:
        if observation.ego.speed_mps <= 0.15:
            return replace(
                command,
                throttle=0.0,
                brake=1.0,
                gear="P",
            )
        return replace(
            command,
            throttle=0.0,
            brake=self.config.intersection_hold_brake,
        )
