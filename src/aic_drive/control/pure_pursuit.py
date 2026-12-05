from __future__ import annotations

from dataclasses import dataclass
from math import atan, atan2, cos, sin, sqrt

from aic_drive.control.geometry import (
    max_curvature_ahead,
    normalize_angle,
    path_remaining_distance,
    point_at_lookahead,
    project_point_to_polyline,
    signed_cross_track_distance,
)
from aic_drive.domain import ControlCommand, Observation, Vec2


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class PurePursuitConfig:
    wheelbase_m: float = 2.7
    max_steering_rad: float = 0.6
    lookahead_min_m: float = 2.5
    lookahead_max_m: float = 8.0
    lookahead_speed_gain_s: float = 0.7
    curve_lookahead_m: float = 2.5
    curve_curvature_threshold: float = 0.02
    curve_max_throttle: float = 0.006
    cross_track_gain_per_m: float = 0.3
    max_speed_mps: float = 8.33
    base_throttle: float = 0.0
    throttle_speed_gain_per_mps: float = 0.02
    max_throttle: float = 0.08
    brake_speed_gain_per_mps: float = 0.08
    max_brake: float = 0.12
    route_end_decel_mps2: float = 0.5
    route_end_tolerance_m: float = 0.15
    route_end_stop_speed_mps: float = 0.08
    max_lateral_acceleration_mps2: float = 2.0
    curvature_lookahead_m: float = 15.0
    acceleration_guard_mps2: float = 3.5


class PurePursuitController:
    def __init__(self, config: PurePursuitConfig | None = None) -> None:
        self.config = config or PurePursuitConfig()
        self._route = ()
        self._route_progress_index = 0

    def reset(self, observation: Observation) -> None:
        self._route = observation.route
        self._route_progress_index = 0

    def step(
        self,
        observation: Observation,
        *,
        target_speed_mps: float | None = None,
        stop_at_route_end: bool = False,
        stop_point: Vec2 | None = None,
        cross_track_gain_per_m: float | None = None,
        max_brake: float | None = None,
        throttle_speed_gain_per_mps: float | None = None,
        max_throttle: float | None = None,
        route_end_decel_mps2: float | None = None,
        stop_distance_tolerance_m: float | None = None,
        stop_speed_mps: float | None = None,
        curvature_lookahead_m: float | None = None,
        max_lateral_acceleration_mps2: float | None = None,
        curve_max_throttle: float | None = None,
        curve_lookahead_m: float | None = None,
    ) -> ControlCommand:
        route = observation.route or self._route
        if len(route) < 2:
            return ControlCommand(brake=1.0, gear="D")

        speed = max(0.0, observation.ego.speed_mps)
        pose = observation.ego.pose
        projection = project_point_to_polyline(
            pose.position,
            route,
            start_index=max(0, self._route_progress_index - 3),
            end_index=min(len(route) - 1, self._route_progress_index + 80),
        )
        if projection is None:
            return ControlCommand(brake=1.0, gear="D")
        self._route_progress_index = projection.segment_index

        lookahead = _clamp(
            self.config.lookahead_min_m
            + self.config.lookahead_speed_gain_s * speed,
            self.config.lookahead_min_m,
            self.config.lookahead_max_m,
        )
        curvature = max_curvature_ahead(
            route,
            pose.position,
            (
                self.config.curvature_lookahead_m
                if curvature_lookahead_m is None
                else curvature_lookahead_m
            ),
            projection=projection,
        )
        if curvature >= self.config.curve_curvature_threshold:
            lookahead = min(
                lookahead,
                (
                    self.config.curve_lookahead_m
                    if curve_lookahead_m is None
                    else curve_lookahead_m
                ),
            )
        target = point_at_lookahead(
            route,
            pose.position,
            lookahead,
            projection=projection,
        )
        if target is None:
            return ControlCommand(brake=1.0, gear="D")

        dx = target.x - pose.x
        dy = target.y - pose.y
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        local_x = cos_heading * dx + sin_heading * dy
        local_y = -sin_heading * dx + cos_heading * dy
        alpha = normalize_angle(atan2(local_y, local_x))

        distance_sq = max(local_x * local_x + local_y * local_y, 1e-9)
        pursuit_curvature = 2.0 * local_y / distance_sq
        steering_angle = atan(self.config.wheelbase_m * pursuit_curvature)
        steering = _clamp(
            steering_angle / self.config.max_steering_rad,
            -1.0,
            1.0,
        )
        cross_track = signed_cross_track_distance(
            route,
            pose.position,
            projection=projection,
        )
        if cross_track is not None:
            cross_track_gain = (
                self.config.cross_track_gain_per_m
                if cross_track_gain_per_m is None
                else cross_track_gain_per_m
            )
            steering = _clamp(
                steering - cross_track_gain * cross_track,
                -1.0,
                1.0,
            )

        desired_speed = (
            self.config.max_speed_mps
            if target_speed_mps is None
            else max(0.0, min(self.config.max_speed_mps, target_speed_mps))
        )
        if curvature > 1e-6:
            lateral_acceleration_limit = (
                self.config.max_lateral_acceleration_mps2
                if max_lateral_acceleration_mps2 is None
                else max_lateral_acceleration_mps2
            )
            desired_speed = min(
                desired_speed,
                sqrt(lateral_acceleration_limit / curvature),
            )
        stop_distance = None
        stop_target_passed = False
        if stop_point is not None:
            stop_distance = pose.position.distance_to(stop_point)
            stop_dx = stop_point.x - pose.x
            stop_dy = stop_point.y - pose.y
            stop_longitudinal = (
                cos(pose.heading_rad) * stop_dx
                + sin(pose.heading_rad) * stop_dy
            )
            stop_target_passed = stop_longitudinal < 0.0
        elif stop_at_route_end:
            remaining = path_remaining_distance(
                route,
                pose.position,
                projection=projection,
            )
            stop_distance = remaining

        if stop_distance is not None:
            stopping_decel = (
                self.config.route_end_decel_mps2
                if route_end_decel_mps2 is None
                else route_end_decel_mps2
            )
            stop_tolerance = (
                self.config.route_end_tolerance_m
                if stop_distance_tolerance_m is None
                else stop_distance_tolerance_m
            )
            park_speed = (
                self.config.route_end_stop_speed_mps
                if stop_speed_mps is None
                else stop_speed_mps
            )
            braking_speed = 0.0
            if not stop_target_passed:
                braking_speed = sqrt(
                    2.0
                    * stopping_decel
                    * max(0.0, stop_distance - stop_tolerance)
                )
            desired_speed = min(desired_speed, braking_speed)
            if (
                stop_distance <= stop_tolerance
                and speed <= park_speed
            ):
                return ControlCommand(brake=1.0, gear="P")
            if (
                stop_target_passed
                and stop_distance <= 1.5
                and speed <= park_speed
            ):
                return ControlCommand(brake=1.0, gear="P")

        speed_error = desired_speed - speed
        if speed_error >= 0.0:
            throttle_gain = (
                self.config.throttle_speed_gain_per_mps
                if throttle_speed_gain_per_mps is None
                else throttle_speed_gain_per_mps
            )
            throttle_limit = (
                self.config.max_throttle
                if max_throttle is None
                else max_throttle
            )
            throttle = _clamp(
                self.config.base_throttle
                + speed_error * throttle_gain,
                0.0,
                throttle_limit,
            )
            if curvature >= self.config.curve_curvature_threshold:
                throttle_limit = (
                    self.config.curve_max_throttle
                    if curve_max_throttle is None
                    else curve_max_throttle
                )
                throttle = min(throttle, throttle_limit)
            if observation.ego.acceleration_mps2 > self.config.acceleration_guard_mps2:
                throttle = 0.0
            brake = 0.0
        else:
            throttle = 0.0
            brake_limit = (
                self.config.max_brake if max_brake is None else max_brake
            )
            brake = _clamp(
                -speed_error * self.config.brake_speed_gain_per_mps,
                0.0,
                brake_limit,
            )

        # A large heading error at speed should reduce throttle before turning.
        if abs(alpha) > 1.0 and speed > 2.0:
            throttle *= 0.5

        return ControlCommand(
            throttle=throttle,
            brake=brake,
            steering=steering,
            gear="D",
        )

