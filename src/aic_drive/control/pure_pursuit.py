from __future__ import annotations

from dataclasses import dataclass
from math import atan, atan2, cos, sin, sqrt

from aic_drive.control.geometry import (
    max_curvature_ahead,
    normalize_angle,
    path_remaining_distance,
    point_at_lookahead,
)
from aic_drive.domain import ControlCommand, Observation


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


@dataclass(frozen=True)
class PurePursuitConfig:
    wheelbase_m: float = 2.7
    max_steering_rad: float = 0.6
    lookahead_min_m: float = 2.5
    lookahead_max_m: float = 8.0
    lookahead_speed_gain_s: float = 0.7
    max_speed_mps: float = 8.33
    base_throttle: float = 0.05
    throttle_speed_gain_per_mps: float = 0.03
    max_throttle: float = 0.3
    brake_speed_gain_per_mps: float = 0.12
    max_brake: float = 0.45
    route_end_decel_mps2: float = 2.5
    route_end_tolerance_m: float = 0.15
    route_end_stop_speed_mps: float = 0.08
    max_lateral_acceleration_mps2: float = 2.0
    curvature_lookahead_m: float = 15.0


class PurePursuitController:
    def __init__(self, config: PurePursuitConfig | None = None) -> None:
        self.config = config or PurePursuitConfig()
        self._route = ()

    def reset(self, observation: Observation) -> None:
        self._route = observation.route

    def step(
        self,
        observation: Observation,
        *,
        target_speed_mps: float | None = None,
        stop_at_route_end: bool = False,
    ) -> ControlCommand:
        route = observation.route or self._route
        if len(route) < 2:
            return ControlCommand(brake=1.0, gear="D")

        speed = max(0.0, observation.ego.speed_mps)
        lookahead = _clamp(
            self.config.lookahead_min_m
            + self.config.lookahead_speed_gain_s * speed,
            self.config.lookahead_min_m,
            self.config.lookahead_max_m,
        )
        target = point_at_lookahead(
            route,
            observation.ego.pose.position,
            lookahead,
        )
        if target is None:
            return ControlCommand(brake=1.0, gear="D")

        pose = observation.ego.pose
        dx = target.x - pose.x
        dy = target.y - pose.y
        cos_heading = cos(pose.heading_rad)
        sin_heading = sin(pose.heading_rad)
        local_x = cos_heading * dx + sin_heading * dy
        local_y = -sin_heading * dx + cos_heading * dy
        alpha = normalize_angle(atan2(local_y, local_x))

        distance_sq = max(local_x * local_x + local_y * local_y, 1e-9)
        curvature = 2.0 * local_y / distance_sq
        steering_angle = atan(self.config.wheelbase_m * curvature)
        steering = _clamp(
            steering_angle / self.config.max_steering_rad,
            -1.0,
            1.0,
        )

        desired_speed = (
            self.config.max_speed_mps
            if target_speed_mps is None
            else max(0.0, min(self.config.max_speed_mps, target_speed_mps))
        )
        curvature = max_curvature_ahead(
            route,
            observation.ego.pose.position,
            self.config.curvature_lookahead_m,
        )
        if curvature > 1e-6:
            desired_speed = min(
                desired_speed,
                sqrt(self.config.max_lateral_acceleration_mps2 / curvature),
            )
        if stop_at_route_end:
            remaining = path_remaining_distance(route, observation.ego.pose.position)
            braking_speed = sqrt(
                2.0
                * self.config.route_end_decel_mps2
                * max(0.0, remaining - self.config.route_end_tolerance_m)
            )
            desired_speed = min(desired_speed, braking_speed)
            if (
                remaining <= self.config.route_end_tolerance_m
                and speed <= self.config.route_end_stop_speed_mps
            ):
                return ControlCommand(brake=1.0, gear="P")

        speed_error = desired_speed - speed
        if speed_error >= 0.0:
            throttle = _clamp(
                self.config.base_throttle
                + speed_error * self.config.throttle_speed_gain_per_mps,
                0.0,
                self.config.max_throttle,
            )
            brake = 0.0
        else:
            throttle = 0.0
            brake = _clamp(
                -speed_error * self.config.brake_speed_gain_per_mps,
                0.0,
                self.config.max_brake,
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

